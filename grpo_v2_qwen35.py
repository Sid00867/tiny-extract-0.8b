#!/usr/bin/env python3
"""Lean Phase 2b GRPO (RL) & fast vLLM Eval for Qwen/Qwen3.5-0.8B on SOB v2.

Starts from the trained SFT v2 checkpoint (`sob_v2_sft/checkpoints/sft-v2-base-08b/best`),
trains with GRPO on `445 audio + 684 image + 300 hard text` prompts using deterministic
SOB verifiers (`jsonschema` + leaf exact match + token F1 + path F1 + loop penalty),
and evaluates on held-out `test_663` with vLLM.
"""

import argparse
import gc
import inspect
import json
import os
import random
import re
import shutil
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EVAL_MAX_NEW_TOKENS = 3072

SYSTEM_PROMPT = (
    "You are a precise structured information extraction assistant. "
    "Extract the requested information from the provided context and return ONLY a raw, "
    "valid JSON object that strictly conforms to the provided JSON Schema. "
    "Do NOT wrap the JSON in markdown code fences (no ```json or ```). "
    "Do NOT include any explanations, preamble, or extra text outside the JSON object."
)

USER_PROMPT_TEMPLATE = (
    "Context:\n"
    "{context}\n\n"
    "Question:\n"
    "{question}\n\n"
    "JSON Schema:\n"
    "{json_schema}\n\n"
    "Return ONLY the raw JSON object matching the schema."
)

FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", flags=re.DOTALL)
TOKEN_RE = re.compile(r"\w+")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_eval_prompt(tokenizer: Any, record: Dict[str, Any], max_prompt_tokens: int) -> Tuple[str, int, bool]:
    context = record["context"]
    user_content = USER_PROMPT_TEMPLATE.format(
        context=context,
        question=record["question"],
        json_schema=record["json_schema"],
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) <= max_prompt_tokens:
        return prompt, len(token_ids), False

    empty_user = USER_PROMPT_TEMPLATE.format(
        context="",
        question=record["question"],
        json_schema=record["json_schema"],
    )
    empty_prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": empty_user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    overhead = len(tokenizer.encode(empty_prompt, add_special_tokens=False))
    allowed_ctx = max(64, max_prompt_tokens - overhead - 16)
    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    while True:
        trunc_ctx = tokenizer.decode(ctx_ids[:allowed_ctx], skip_special_tokens=True)
        user_content = USER_PROMPT_TEMPLATE.format(
            context=trunc_ctx,
            question=record["question"],
            json_schema=record["json_schema"],
        )
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        final_len = len(tokenizer.encode(prompt, add_special_tokens=False))
        if final_len <= max_prompt_tokens or allowed_ctx <= 64:
            return prompt, final_len, True
        allowed_ctx = max(64, allowed_ctx - max(32, final_len - max_prompt_tokens + 16))


def strip_markdown_fences(raw_text: str) -> str:
    m = FENCE_RE.match(raw_text)
    return m.group(1) if m else raw_text.strip()


def flatten_leaves(obj: Any, prefix: str = "") -> Dict[str, Any]:
    leaves: Dict[str, Any] = {}
    if isinstance(obj, dict):
        if len(obj) == 0:
            leaves[prefix] = {}
        else:
            for k in sorted(obj.keys()):
                new_prefix = f"{prefix}.{k}" if prefix else str(k)
                leaves.update(flatten_leaves(obj[k], new_prefix))
    elif isinstance(obj, list):
        if len(obj) == 0:
            leaves[prefix] = []
        else:
            for i, item in enumerate(obj):
                leaves.update(flatten_leaves(item, f"{prefix}[{i}]"))
    else:
        leaves[prefix] = obj
    return leaves


def canon_str(val: str, ci: bool) -> str:
    s = unicodedata.normalize("NFC", val.strip())
    return s.lower() if ci else s


def leaf_values_equal(a: Any, b: Any, ci: bool = False) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and (a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, str) and isinstance(b, str):
        return canon_str(a, ci) == canon_str(b, ci)
    if isinstance(a, dict) and isinstance(b, dict):
        return len(a) == 0 and len(b) == 0
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == 0 and len(b) == 0
    return False


def token_f1(pred_val: Any, gt_val: Any) -> float:
    if leaf_values_equal(pred_val, gt_val, ci=True):
        return 1.0
    p_toks = TOKEN_RE.findall(str(pred_val).lower())
    g_toks = TOKEN_RE.findall(str(gt_val).lower())
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return (2.0 * prec * rec) / (prec + rec)


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def sob_reward_func(completions: List[Any], **kwargs: Any) -> List[float]:
    """Deterministic SOB reward in [-0.25, 1.0] per rollout."""
    import jsonschema

    schemas = kwargs["json_schema"]
    targets = kwargs["validated_output"]
    comp_ids_list = kwargs.get("completion_ids")
    max_comp_len = int(kwargs.get("max_completion_length_cfg", EVAL_MAX_NEW_TOKENS))

    rewards: List[float] = []
    for idx, (comp, schema_str, target_str) in enumerate(zip(completions, schemas, targets)):
        raw = _extract_text(comp)
        truncated = False
        if comp_ids_list is not None and idx < len(comp_ids_list):
            if len(comp_ids_list[idx]) >= max_comp_len:
                truncated = True

        try:
            pred_obj = json.loads(raw)
            strict_parse = isinstance(pred_obj, (dict, list))
        except Exception:
            pred_obj = None
            strict_parse = False

        if not strict_parse:
            rewards.append(-0.25 if truncated else 0.0)
            continue

        try:
            schema = json.loads(schema_str)
            jsonschema.validate(instance=pred_obj, schema=schema)
            strict_schema = True
        except Exception:
            strict_schema = False

        if not strict_schema:
            rewards.append(-0.10 if truncated else 0.05)
            continue

        gt_obj = json.loads(target_str)
        gt_leaves = flatten_leaves(gt_obj)
        pred_leaves = flatten_leaves(pred_obj)
        gt_cnt = len(gt_leaves)

        if gt_cnt == 0:
            leaf_em = 1.0 if len(pred_leaves) == 0 else 0.0
            mean_tf1 = leaf_em
            path_f1 = 1.0 if len(pred_leaves) == 0 else 0.0
            exact_cs = 1.0 if len(pred_leaves) == 0 else 0.0
        else:
            matched_cs = 0
            tf1_sum = 0.0
            for path, gt_val in gt_leaves.items():
                if path in pred_leaves:
                    if leaf_values_equal(pred_leaves[path], gt_val, ci=False):
                        matched_cs += 1
                    tf1_sum += token_f1(pred_leaves[path], gt_val)
            leaf_em = matched_cs / gt_cnt
            mean_tf1 = tf1_sum / gt_cnt
            overlap = len(set(gt_leaves.keys()) & set(pred_leaves.keys()))
            if overlap == 0:
                path_f1 = 0.0
            else:
                p_prec = overlap / max(1, len(pred_leaves))
                p_rec = overlap / gt_cnt
                path_f1 = (2.0 * p_prec * p_rec) / (p_prec + p_rec)
            extra = len(set(pred_leaves.keys()) - set(gt_leaves.keys()))
            exact_cs = 1.0 if (matched_cs == gt_cnt and extra == 0) else 0.0

        r = 0.25 + (0.35 * leaf_em) + (0.10 * mean_tf1) + (0.15 * path_f1) + (0.15 * exact_cs)
        if truncated:
            r -= 0.25
        rewards.append(float(r))
    return rewards


def build_rl_records(train_records: List[Dict[str, Any]], max_text: int = 300, seed: int = 42) -> List[Dict[str, Any]]:
    audio = [r for r in train_records if r["modality"] == "audio"]
    image = [r for r in train_records if r["modality"] == "image"]
    hard_text = [
        r for r in train_records
        if r["modality"] == "text" and r.get("schema_complexity") == "hard"
    ]
    rng = random.Random(seed)
    rng.shuffle(hard_text)
    selected = audio + image + hard_text[:max_text]
    rng.shuffle(selected)
    return selected


def run_grpo(
    init_model_dir: Path,
    data_dir: Path,
    out_dir: Path,
    run_name: str,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    num_generations: int,
    max_train_minutes: float,
    smoke: bool,
    use_vllm: bool,
    resume: bool = False,
) -> Path:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    start_t = time.perf_counter()
    train_records = load_jsonl(data_dir / "train_v2.jsonl")
    if smoke:
        audio_s = sorted([r for r in train_records if r["modality"] == "audio"], key=lambda x: len(x["context"]), reverse=True)[:2]
        image_s = [r for r in train_records if r["modality"] == "image"][:2]
        text_s = [r for r in train_records if r["modality"] == "text" and r.get("schema_complexity") == "hard"][:4]
        rl_records = audio_s + image_s + text_s
    else:
        rl_records = build_rl_records(train_records, max_text=300, seed=42)

    print(f"[{'smoke' if smoke else run_name}] Loading tokenizer from {init_model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(str(init_model_dir))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    rows = []
    trunc_cnt = 0
    for r in rl_records:
        prompt, _, tr = format_eval_prompt(tokenizer, r, max_prompt_tokens=max_prompt_tokens)
        if tr:
            trunc_cnt += 1
        rows.append({
            "prompt": prompt,
            "json_schema": r["json_schema"],
            "validated_output": r["validated_output"],
            "modality": r["modality"],
            "record_id": r["record_id"],
        })
    ds = Dataset.from_list(rows)
    print(f"[{'smoke' if smoke else run_name}] RL dataset={len(ds)} prompts (prompt_truncated={trunc_cnt}), counts={Counter(r['modality'] for r in rl_records)}")

    run_dir = Path("/tmp/sob_grpo_smoke") if smoke else (out_dir / "checkpoints" / run_name)
    if smoke and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_kwargs: Dict[str, Any] = {"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    try:
        model = AutoModelForImageTextToText.from_pretrained(str(init_model_dir), **model_kwargs)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(str(init_model_dir), **model_kwargs)

    frozen_cnt, trainable_cnt = 0, 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False
            frozen_cnt += param.numel()
        else:
            param.requires_grad = True
            trainable_cnt += param.numel()
    model.config.use_cache = False
    print(f"[{'smoke' if smoke else run_name}] Params: trainable={trainable_cnt:,}, frozen_vision={frozen_cnt:,}")

    class TimeBudgetCallback(TrainerCallback):
        def __init__(self, max_seconds: float):
            self.t0 = time.perf_counter()
            self.max_seconds = max_seconds

        def on_step_end(self, args, state, control, **kwargs):
            elapsed = time.perf_counter() - self.t0
            if elapsed >= self.max_seconds:
                print(f"[TimeBudgetCallback] Reached {elapsed/60:.1f}m >= {self.max_seconds/60:.1f}m. Stopping cleanly.")
                control.should_training_stop = True

    cfg_kwargs: Dict[str, Any] = {
        "output_dir": str(run_dir),
        "bf16": True,
        "optim": "adamw_torch_fused",
        "learning_rate": 2e-6,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 1 if smoke else 20,
        "beta": 0.02,
        "per_device_train_batch_size": num_generations,
        "gradient_accumulation_steps": 1 if smoke else 4,
        "num_generations": num_generations,
        "max_prompt_length": max_prompt_tokens,
        "max_completion_length": max_completion_tokens,
        "temperature": 0.8,
        "mask_truncated_completions": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "cast_lm_head_to_fp32": False,
        "dataloader_num_workers": 0,
        "logging_steps": 1 if smoke else 5,
        "report_to": "none",
        "seed": 42,
        "num_train_epochs": 1,
        "save_strategy": "no" if smoke else "steps",
        "save_steps": 50,
        "save_total_limit": 2,
        "use_vllm": use_vllm,
    }
    if use_vllm:
        cfg_kwargs.update({
            "vllm_mode": "colocate",
            "vllm_gpu_memory_utilization": 0.30,
            "vllm_max_model_length": max_prompt_tokens + max_completion_tokens,
            "vllm_enable_sleep_mode": True,
        })
    if smoke:
        cfg_kwargs["max_steps"] = 3

    valid_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    dropped = [k for k in cfg_kwargs if k not in valid_params]
    if dropped:
        print(f"Dropped unsupported GRPOConfig keys: {dropped}")
    grpo_args = GRPOConfig(**{k: v for k, v in cfg_kwargs.items() if k in valid_params})

    torch.cuda.reset_peak_memory_stats()
    trainer = GRPOTrainer(
        model=model,
        args=grpo_args,
        reward_funcs=sob_reward_func,
        train_dataset=ds,
        processing_class=tokenizer,
        callbacks=[TimeBudgetCallback(max_train_minutes * 60.0)],
    )
    train_out = trainer.train(resume_from_checkpoint=True if (resume and not smoke) else None)
    wall_s = time.perf_counter() - start_t
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    best_dir = run_dir / "best"
    if not smoke:
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        meta = {
            "init_model_dir": str(init_model_dir),
            "run_name": run_name,
            "rl_prompts": len(ds),
            "num_generations": num_generations,
            "use_vllm": use_vllm,
            "wall_s": round(wall_s, 1),
            "max_vram_gb": round(vram_gb, 2),
            "train_loss": float(train_out.training_loss),
            "log_history": trainer.state.log_history,
        }
        (results_dir / f"{run_name}_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[GRPO DONE] wall={wall_s:.1f}s, loss={train_out.training_loss:.4f}, peak_vram={vram_gb:.2f} GB -> {best_dir}")
    else:
        print(f"[GRPO SMOKE PASSED] wall={wall_s:.1f}s, loss={train_out.training_loss:.4f}, peak_vram={vram_gb:.2f} GB")

    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return best_dir


def score_prediction(raw_text: str, json_schema_str: str, validated_output_str: str) -> Dict[str, Any]:
    import jsonschema

    schema = json.loads(json_schema_str)
    gt_obj = json.loads(validated_output_str)
    gt_leaves = flatten_leaves(gt_obj)
    gt_leaf_count = len(gt_leaves)
    has_think = ("<think>" in raw_text) or ("</think>" in raw_text)

    strict_parse_ok = False
    strict_obj = None
    try:
        strict_obj = json.loads(raw_text)
        strict_parse_ok = True
    except Exception:
        pass

    lenient_parse_ok = strict_parse_ok
    lenient_obj = strict_obj
    if not strict_parse_ok:
        try:
            lenient_obj = json.loads(strip_markdown_fences(raw_text))
            lenient_parse_ok = True
        except Exception:
            pass

    strict_schema_ok = False
    if strict_parse_ok:
        try:
            jsonschema.validate(instance=strict_obj, schema=schema)
            strict_schema_ok = True
        except Exception:
            pass

    lenient_schema_ok = strict_schema_ok
    if not strict_schema_ok and lenient_parse_ok:
        try:
            jsonschema.validate(instance=lenient_obj, schema=schema)
            lenient_schema_ok = True
        except Exception:
            pass

    matched_cs, matched_ci, extra_keys = 0, 0, 0
    exact_cs, exact_ci = False, False
    if strict_parse_ok:
        pred_leaves = flatten_leaves(strict_obj)
        extra_keys = len(set(pred_leaves.keys()) - set(gt_leaves.keys()))
        for path, gt_val in gt_leaves.items():
            if path in pred_leaves:
                if leaf_values_equal(pred_leaves[path], gt_val, ci=False):
                    matched_cs += 1
                if leaf_values_equal(pred_leaves[path], gt_val, ci=True):
                    matched_ci += 1
        exact_cs = (matched_cs == gt_leaf_count) and (extra_keys == 0)
        exact_ci = (matched_ci == gt_leaf_count) and (extra_keys == 0)

    return {
        "strict_parse_ok": strict_parse_ok,
        "lenient_parse_ok": lenient_parse_ok,
        "strict_schema_ok": strict_schema_ok,
        "lenient_schema_ok": lenient_schema_ok,
        "gt_leaf_count": gt_leaf_count,
        "matched_leaves_cs": matched_cs,
        "matched_leaves_ci": matched_ci,
        "extra_keys": extra_keys,
        "exact_match_cs": exact_cs,
        "exact_match_ci": exact_ci,
        "has_think": has_think,
    }


def aggregate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    total_gt = sum(r["gt_leaf_count"] for r in rows)
    m_cs = sum(r["matched_leaves_cs"] for r in rows)
    m_ci = sum(r["matched_leaves_ci"] for r in rows)
    lats = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    hit_max = sum(
        1 for r in rows
        if (r.get("generated_tokens", 0) >= EVAL_MAX_NEW_TOKENS) or (r.get("finish_reason") == "length")
    )
    return {
        "n": n,
        "strict_parse_rate": sum(1 for r in rows if r["strict_parse_ok"]) / n,
        "lenient_parse_rate": sum(1 for r in rows if r["lenient_parse_ok"]) / n,
        "strict_schema_rate": sum(1 for r in rows if r["strict_schema_ok"]) / n,
        "lenient_schema_rate": sum(1 for r in rows if r["lenient_schema_ok"]) / n,
        "leaf_acc_cs": (m_cs / total_gt) if total_gt > 0 else 0.0,
        "exact_match_cs": sum(1 for r in rows if r["exact_match_cs"]) / n,
        "leaf_acc_ci": (m_ci / total_gt) if total_gt > 0 else 0.0,
        "exact_match_ci": sum(1 for r in rows if r["exact_match_ci"]) / n,
        "total_gt_leaves": total_gt,
        "median_latency_s": statistics.median(lats) if lats else None,
        "hit_max_tokens_count": hit_max,
        "truncated_count": sum(1 for r in rows if r.get("truncated")),
    }


def run_eval(ckpt_dir: Path, data_dir: Path, out_dir: Path, run_name: str, max_seq_len: int) -> None:
    import torch
    from transformers import AutoTokenizer

    test_records = load_jsonl(data_dir / "test_663_resolved.jsonl")
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))

    prompts, prompt_toks, trunc_flags = [], [], []
    max_prompt_tokens = max_seq_len - EVAL_MAX_NEW_TOKENS
    for r in test_records:
        p, pt, tr = format_eval_prompt(tokenizer, r, max_prompt_tokens=max_prompt_tokens)
        prompts.append(p)
        prompt_toks.append(pt)
        trunc_flags.append(tr)

    t0 = time.perf_counter()
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(ckpt_dir),
        dtype="bfloat16",
        max_model_len=max_seq_len,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=EVAL_MAX_NEW_TOKENS)
    outputs = llm.generate(prompts, sp)
    wall_s = time.perf_counter() - t0
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    scored_rows = []
    for r, pt, tr, out in zip(test_records, prompt_toks, trunc_flags, outputs):
        o = out.outputs[0]
        raw_out = o.text
        gen_tok = len(o.token_ids)
        finish_reason = o.finish_reason or ("length" if gen_tok >= EVAL_MAX_NEW_TOKENS else "stop")
        sc = score_prediction(raw_out, r["json_schema"], r["validated_output"])
        scored_rows.append({
            "label": run_name,
            "ckpt_path": str(ckpt_dir),
            "record_id": r["record_id"],
            "modality": r["modality"],
            "schema_complexity": r["schema_complexity"],
            "question_difficulty": r["question_difficulty"],
            "prompt_tokens": pt,
            "generated_tokens": gen_tok,
            "truncated": tr,
            "finish_reason": finish_reason,
            "latency_s": round(wall_s / len(test_records), 4),
            "raw_output": raw_out,
            **sc,
        })

    (results_dir / f"{run_name}.jsonl").write_text(
        "\n".join(json.dumps(x) for x in scored_rows) + "\n", encoding="utf-8"
    )
    overall = aggregate_metrics(scored_rows)
    by_mod = {m: aggregate_metrics([r for r in scored_rows if r["modality"] == m]) for m in ("text", "image", "audio")}
    by_comp = {c: aggregate_metrics([r for r in scored_rows if r["schema_complexity"] == c]) for c in ("medium", "hard")}

    summary = {
        "model": run_name,
        "eval_engine": "vllm",
        "eval_wall_s": round(wall_s, 2),
        "overall": overall,
        "by_modality": by_mod,
        "by_schema_complexity": by_comp,
    }
    (results_dir / "summary_663.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# SOB v2 GRPO Results (Held-Out 663 Records)",
        "",
        f"Model: `{run_name}` | Engine: `vllm` | Wall: `{wall_s:.1f}s` | Greedy decode (`max_new_tokens={EVAL_MAX_NEW_TOKENS}`)",
        "",
        "## Overall (N = 663)",
        "",
        "| Strict Parse | Lenient Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Hit Max Tok |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {overall['strict_parse_rate']*100:.2f}% | {overall['lenient_parse_rate']*100:.2f}% | {overall['strict_schema_rate']*100:.2f}% | {overall['leaf_acc_cs']*100:.2f}% | {overall['exact_match_cs']*100:.2f}% | {overall['leaf_acc_ci']*100:.2f}% | {overall['hit_max_tokens_count']} |",
        "",
        "## By Modality",
        "",
        "| Modality | N | Strict Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Hit Max Tok |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("text", "image", "audio"):
        bm = by_mod[m]
        lines.append(
            f"| {m} | {bm['n']} | {bm['strict_parse_rate']*100:.2f}% | {bm['strict_schema_rate']*100:.2f}% | "
            f"{bm['leaf_acc_cs']*100:.2f}% | {bm['exact_match_cs']*100:.2f}% | {bm['hit_max_tokens_count']} |"
        )
    md = "\n".join(lines) + "\n"
    (results_dir / "summary_663.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "train", "eval", "all"], required=True)
    p.add_argument("--init-model-dir", default="sob_v2_sft/checkpoints/sft-v2-base-08b/best")
    p.add_argument("--data-dir", default="sob_v2_data")
    p.add_argument("--out-dir", default="sob_v2_grpo")
    p.add_argument("--run-name", default="sft-v2-grpo-08b")
    p.add_argument("--max-prompt-tokens", type=int, default=21504)
    p.add_argument("--max-completion-tokens", type=int, default=3072)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--max-train-minutes", type=float, default=70.0)
    p.add_argument("--no-vllm", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    init_dir = Path(args.init_model_dir)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    if args.mode == "smoke":
        run_grpo(
            init_dir, data_dir, out_dir, args.run_name,
            args.max_prompt_tokens, args.max_completion_tokens,
            args.num_generations, args.max_train_minutes,
            smoke=True, use_vllm=not args.no_vllm,
        )
    elif args.mode == "train":
        run_grpo(
            init_dir, data_dir, out_dir, args.run_name,
            args.max_prompt_tokens, args.max_completion_tokens,
            args.num_generations, args.max_train_minutes,
            smoke=False, use_vllm=not args.no_vllm, resume=args.resume,
        )
    elif args.mode == "eval":
        ckpt = out_dir / "checkpoints" / args.run_name / "best"
        run_eval(ckpt, data_dir, out_dir, args.run_name, args.max_prompt_tokens + args.max_completion_tokens)
    elif args.mode == "all":
        best_dir = run_grpo(
            init_dir, data_dir, out_dir, args.run_name,
            args.max_prompt_tokens, args.max_completion_tokens,
            args.num_generations, args.max_train_minutes,
            smoke=False, use_vllm=not args.no_vllm,
        )
        run_eval(best_dir, data_dir, out_dir, args.run_name, args.max_prompt_tokens + args.max_completion_tokens)


if __name__ == "__main__":
    main()
