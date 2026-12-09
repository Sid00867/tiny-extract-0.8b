import inspect
import json
import math
import re
import shutil
import statistics
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
WSP_MODEL = "RikiyaT/Qwen3.5-0.8B-weight-space-programming"
MAX_SEQ_LEN = 24576
EVAL_MAX_MODEL_LEN = 65536
EVAL_MAX_NEW_TOKENS = 2048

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

hf_vol = modal.Volume.from_name("sob-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("sob-sft-checkpoints", create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "datasets",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
        "protobuf",
    )
    .env({"HF_HOME": "/cache/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)

# Identical to modal_diagnose_08b.py / modal_eval_unlooped.py to reuse cached vLLM image
eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "transformers", "huggingface_hub", "torch", "accelerate")
    .env({"HF_HOME": "/cache/hf"})
)

app = modal.App("sob-sft-qwen35-08b")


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


def encode_sft_example(tokenizer: Any, record: Dict[str, Any], max_seq_len: int = MAX_SEQ_LEN) -> Dict[str, Any]:
    eos = tokenizer.eos_token or "<|im_end|>"
    target_text = record["validated_output"] + eos
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    # Always preserve full target_ids; truncate only context if total exceeds max_seq_len
    max_prompt_tokens = max(128, max_seq_len - len(target_ids))
    prompt, _, truncated = format_eval_prompt(tokenizer, record, max_prompt_tokens=max_prompt_tokens)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_seq_len:
        # Safety trim from prompt tail only if target alone was huge
        keep_p = max(64, max_seq_len - len(target_ids))
        prompt_ids = prompt_ids[:keep_p]
        input_ids = (prompt_ids + target_ids)[:max_seq_len]
        truncated = True

    labels = ([-100] * len(prompt_ids)) + input_ids[len(prompt_ids):]
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "length": len(input_ids),
        "truncated": truncated,
    }


@app.function(
    gpu="A100-80GB",
    image=train_image,
    volumes={"/cache": hf_vol, "/checkpoints": ckpt_vol},
    timeout=7200,
)
def train_sft(
    model_id: str,
    run_name: str,
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    smoke: bool = False,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    class ListDataset(Dataset):
        def __init__(self, items: List[Dict[str, Any]]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            return self.items[idx]

    class SFTCollator:
        def __init__(self, pad_token_id: int):
            self.pad_token_id = pad_token_id

        def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
            max_len = max(len(f["input_ids"]) for f in features)
            batch_ids, batch_mask, batch_labels = [], [], []
            for f in features:
                pad_n = max_len - len(f["input_ids"])
                batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
                batch_mask.append(f["attention_mask"] + [0] * pad_n)
                batch_labels.append(f["labels"] + [-100] * pad_n)
            return {
                "input_ids": torch.tensor(batch_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
                "labels": torch.tensor(batch_labels, dtype=torch.long),
            }

    print(f"[{run_name}] Loading tokenizer & model {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    except Exception as e:
        print(f"[{run_name}] AutoModelForImageTextToText fallback ({e}); using AutoModelForCausalLM")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )

    frozen_cnt = 0
    trainable_cnt = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False
            frozen_cnt += param.numel()
        else:
            param.requires_grad = True
            trainable_cnt += param.numel()

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print(f"[{run_name}] Params: trainable={trainable_cnt:,}, frozen_vision={frozen_cnt:,}")

    if smoke:
        # Explicitly include the 2 longest audio training examples + 30 text/image examples
        audio_sorted = sorted(
            [r for r in train_records if r["modality"] == "audio"],
            key=lambda x: len(x["context"]),
            reverse=True,
        )
        other_recs = [r for r in train_records if r["modality"] != "audio"][:30]
        train_sub = audio_sorted[:2] + other_recs
        val_sub = val_records[:16]
    else:
        train_sub = train_records
        val_sub = val_records

    t_enc = time.perf_counter()
    train_items = [encode_sft_example(tokenizer, r, MAX_SEQ_LEN) for r in train_sub]
    val_items = [encode_sft_example(tokenizer, r, MAX_SEQ_LEN) for r in val_sub]
    train_trunc = sum(1 for x in train_items if x["truncated"])
    max_train_tok = max(x["length"] for x in train_items)
    print(
        f"[{run_name}] Tokenized train={len(train_items)} (truncated={train_trunc}, max_len={max_train_tok}), "
        f"val={len(val_items)} in {time.perf_counter() - t_enc:.1f}s"
    )

    run_dir = Path("/checkpoints") / run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_dir = run_dir / "best"

    total_steps = 20 if smoke else max(1, math.ceil(len(train_items) / 16) * 2)
    warmup_steps = 1 if smoke else max(1, int(0.05 * total_steps))

    common_args: Dict[str, Any] = {
        "output_dir": str(run_dir),
        "bf16": True,
        "optim": "adamw_torch_fused",
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "learning_rate": 2e-5,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "remove_unused_columns": False,
        "prediction_loss_only": True,
        "logging_steps": 5 if smoke else 10,
        "report_to": "none",
        "seed": 42,
        "dataloader_num_workers": 2,
    }

    if smoke:
        ta_kwargs = {
            **common_args,
            "max_steps": 20,
            "eval_strategy": "steps",
            "eval_steps": 10,
            "save_strategy": "no",
        }
    else:
        ta_kwargs = {
            **common_args,
            "num_train_epochs": 2,
            "eval_strategy": "steps",
            "eval_steps": 186,
            "save_strategy": "steps",
            "save_steps": 186,
            "save_total_limit": 2,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        }

    valid_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    dropped = [k for k in ta_kwargs if k not in valid_params]
    if dropped:
        print(f"[{run_name}] Dropped unsupported TrainingArguments keys: {dropped}")
    args = TrainingArguments(**{k: v for k, v in ta_kwargs.items() if k in valid_params})

    class CompletionOnlyTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            backbone = model.model if hasattr(model, "model") else model.base_model
            outputs = backbone(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                return_dict=True,
            )
            hidden_states = outputs.last_hidden_state
            shift_hidden = hidden_states[:, :-1, :]
            shift_labels = inputs["labels"][:, 1:]
            active_mask = shift_labels != -100
            active_labels = shift_labels[active_mask]
            if active_labels.numel() == 0:
                loss = hidden_states.sum() * 0.0
            else:
                active_hidden = shift_hidden[active_mask]
                lm_head = model.get_output_embeddings()
                active_logits = lm_head(active_hidden).float()
                if num_items_in_batch is not None:
                    loss = F.cross_entropy(active_logits, active_labels, reduction="sum") / num_items_in_batch
                else:
                    loss = F.cross_entropy(active_logits, active_labels, reduction="mean")
            return (loss, outputs) if return_outputs else loss

    trainer = CompletionOnlyTrainer(
        model=model,
        args=args,
        train_dataset=ListDataset(train_items),
        eval_dataset=ListDataset(val_items),
        data_collator=SFTCollator(tokenizer.pad_token_id),
    )

    t0 = time.perf_counter()
    train_out = trainer.train()
    train_wall_s = time.perf_counter() - t0
    final_eval = trainer.evaluate()

    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    try:
        AutoProcessor.from_pretrained(model_id).save_pretrained(str(best_dir))
    except Exception as e:
        print(f"[{run_name}] Note: AutoProcessor save skipped ({e})")

    # Clean up intermediate step checkpoints to keep Volume compact
    for sub in run_dir.iterdir():
        if sub.is_dir() and sub.name.startswith("checkpoint-"):
            shutil.rmtree(sub, ignore_errors=True)

    max_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    hf_vol.commit()
    ckpt_vol.commit()

    log_history = trainer.state.log_history
    return {
        "model_id": model_id,
        "run_name": run_name,
        "best_dir": str(best_dir),
        "smoke": smoke,
        "train_examples": len(train_items),
        "train_truncated": train_trunc,
        "max_train_tokens": max_train_tok,
        "train_wall_s": round(train_wall_s, 1),
        "train_loss": float(train_out.training_loss),
        "best_metric": getattr(trainer.state, "best_metric", None),
        "best_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "final_eval_loss": float(final_eval["eval_loss"]),
        "max_vram_gb": round(max_vram_gb, 2),
        "log_history": log_history,
    }


@app.function(
    gpu="L4",
    image=eval_image,
    volumes={"/cache": hf_vol, "/checkpoints": ckpt_vol},
    timeout=2400,
)
def eval_checkpoint(ckpt_path: str, label: str, test_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ckpt_vol.reload()
    print(f"[{label}] Loading vLLM from {ckpt_path} (max_model_len={EVAL_MAX_MODEL_LEN})...")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)

    llm_kwargs: Dict[str, Any] = {
        "model": ckpt_path,
        "dtype": "bfloat16",
        "max_model_len": EVAL_MAX_MODEL_LEN,
        "gpu_memory_utilization": 0.90,
        "language_model_only": True,
    }
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("language_model_only", None)
        llm = LLM(**llm_kwargs)

    max_prompt_tokens = EVAL_MAX_MODEL_LEN - EVAL_MAX_NEW_TOKENS - 32
    prompts, prompt_lens, trunc_flags = [], [], []
    for rec in test_records:
        p, plen, trunc = format_eval_prompt(tokenizer, rec, max_prompt_tokens=max_prompt_tokens)
        prompts.append(p)
        prompt_lens.append(plen)
        trunc_flags.append(trunc)

    t0 = time.perf_counter()
    outputs = llm.generate(
        prompts,
        SamplingParams(temperature=0.0, max_tokens=EVAL_MAX_NEW_TOKENS),
        use_tqdm=False,
    )
    wall_time_s = time.perf_counter() - t0
    per_rec_fallback = wall_time_s / max(1, len(test_records))
    print(f"[{label}] Evaluated {len(test_records)} records in {wall_time_s:.1f}s")

    results: List[Dict[str, Any]] = []
    for rec, out, plen, trunc in zip(test_records, outputs, prompt_lens, trunc_flags):
        comp = out.outputs[0]
        gen_toks = len(comp.token_ids)
        finish_reason = getattr(comp, "finish_reason", None)
        lat = per_rec_fallback
        m = getattr(out, "metrics", None)
        if m is not None:
            if getattr(m, "finished_time", None) and getattr(m, "first_scheduled_time", None):
                lat = max(0.0, float(m.finished_time - m.first_scheduled_time))
            elif getattr(m, "finished_time", None) and getattr(m, "arrival_time", None):
                lat = max(0.0, float(m.finished_time - m.arrival_time))
        results.append({
            "label": label,
            "ckpt_path": ckpt_path,
            "record_id": rec["record_id"],
            "modality": rec["modality"],
            "schema_complexity": rec["schema_complexity"],
            "question_difficulty": rec.get("question_difficulty"),
            "prompt_tokens": plen,
            "generated_tokens": gen_toks,
            "truncated": trunc,
            "finish_reason": finish_reason,
            "latency_s": round(lat, 4),
            "raw_output": comp.text,
        })

    return {"label": label, "ckpt_path": ckpt_path, "wall_time_s": round(wall_time_s, 2), "results": results}


# --- Local scoring & reporting helpers ---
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

    matched_cs = 0
    matched_ci = 0
    extra_keys = 0
    exact_cs = False
    exact_ci = False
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
    hit_2048 = sum(1 for r in rows if (r.get("generated_tokens", 0) >= 2048) or (r.get("finish_reason") == "length"))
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
        "median_latency_s": statistics.median(lats) if lats else 0.0,
        "think_count": sum(1 for r in rows if r["has_think"]),
        "hit_2048_count": hit_2048,
        "truncated_count": sum(1 for r in rows if r.get("truncated", False)),
    }


def load_local_sft_data(base_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    import pandas as pd
    import pyarrow.parquet as pq

    sft_dir = base_dir / "sft_data"
    train_records = [json.loads(l) for l in (sft_dir / "train_mix.jsonl").open("r", encoding="utf-8") if l.strip()]
    val_records = [json.loads(l) for l in (sft_dir / "val_500.jsonl").open("r", encoding="utf-8") if l.strip()]

    test_manifest = json.loads((sft_dir / "test_663_manifest.json").read_text(encoding="utf-8"))
    lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for modality, rel in [
        ("text", Path("data") / "test-00000-of-00001.parquet"),
        ("image", Path("image") / "train-00000-of-00001.parquet"),
        ("audio", Path("audio") / "train-00000-of-00001.parquet"),
    ]:
        df = pq.read_table(base_dir / rel).to_pandas()
        has_qdiff = "question_difficulty" in df.columns
        for _, row in df.iterrows():
            rid = str(row["record_id"])
            lookup[(modality, rid)] = {
                "record_id": rid,
                "modality": modality,
                "schema_complexity": str(row["schema_complexity"]),
                "question_difficulty": str(row["question_difficulty"]) if has_qdiff and pd.notna(row["question_difficulty"]) else None,
                "context": str(row["context"]),
                "question": str(row["question"]),
                "json_schema": str(row["json_schema"]),
                "validated_output": str(row["validated_output"]),
            }

    test_records = [lookup[(it["modality"], str(it["record_id"]))] for it in test_manifest["records"]]
    assert len(test_records) == 663
    return train_records, val_records, test_records


@app.local_entrypoint()
def main(mode: str = "smoke") -> None:
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "sft_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_records, val_records, test_records = load_local_sft_data(base_dir)
    test_lookup = {(r["modality"], r["record_id"]): r for r in test_records}

    if mode == "smoke":
        print("=== Running 20-step A100-80GB Smoke Train + 2-record L4 vLLM Reload Check ===")
        train_meta = train_sft.remote(BASE_MODEL, "smoke-base-08b", train_records, val_records, True)
        print(json.dumps(train_meta, indent=2))
        smoke_test = [
            next(r for r in test_records if r["modality"] == "text"),
            next(r for r in test_records if r["modality"] == "image"),
        ]
        eval_payload = eval_checkpoint.remote(train_meta["best_dir"], "smoke-base-08b", smoke_test)
        for r in eval_payload["results"]:
            src = test_lookup[(r["modality"], r["record_id"])]
            sc = score_prediction(r["raw_output"], src["json_schema"], src["validated_output"])
            print(f"Smoke eval [{r['modality']}]: strict_parse={sc['strict_parse_ok']} schema={sc['strict_schema_ok']} leaf_cs={sc['matched_leaves_cs']}/{sc['gt_leaf_count']} | out={r['raw_output'][:140]!r}")
        (out_dir / "smoke_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
        return

    if mode != "full":
        raise ValueError(f"Unsupported mode={mode!r}. Use 'smoke' or 'full'.")

    print("=== Launching Parallel Full BF16 SFT on 2x A100-80GB ===")
    jobs = [
        (BASE_MODEL, "sft-base-08b", train_records, val_records, False),
        (WSP_MODEL, "sft-wsp-08b", train_records, val_records, False),
    ]
    train_metas = list(train_sft.starmap(jobs))
    (out_dir / "train_metas.json").write_text(json.dumps(train_metas, indent=2), encoding="utf-8")
    for tm in train_metas:
        print(
            f"[TRAIN DONE] {tm['run_name']}: wall={tm['train_wall_s']}s, "
            f"train_loss={tm['train_loss']:.4f}, best_eval_loss={tm['best_metric']}, max_vram={tm['max_vram_gb']}GB"
        )

    print("=== Launching Parallel Held-Out 663-Record Eval on 2x L4 ===")
    eval_jobs = [(tm["best_dir"], tm["run_name"], test_records) for tm in train_metas]
    eval_payloads = list(eval_checkpoint.starmap(eval_jobs))

    sft_summary: Dict[str, Any] = {"models": {}, "train_metas": train_metas}
    for ep in eval_payloads:
        label = ep["label"]
        scored_rows = []
        with (out_dir / f"{label}.jsonl").open("w", encoding="utf-8") as f:
            for r in ep["results"]:
                src = test_lookup[(r["modality"], r["record_id"])]
                sc = score_prediction(r["raw_output"], src["json_schema"], src["validated_output"])
                entry = {**r, **sc}
                scored_rows.append(entry)
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        sft_summary["models"][label] = {
            "wall_time_s": ep["wall_time_s"],
            "overall": aggregate_metrics(scored_rows),
            "by_modality": {m: aggregate_metrics([x for x in scored_rows if x["modality"] == m]) for m in ["text", "image", "audio"]},
            "by_schema_complexity": {c: aggregate_metrics([x for x in scored_rows if x["schema_complexity"] == c]) for c in ["medium", "hard"]},
            "by_question_difficulty_text": {
                qd: aggregate_metrics([x for x in scored_rows if x["modality"] == "text" and x.get("question_difficulty") == qd])
                for qd in ["easy", "medium", "hard"]
            },
        }

    # Combine with saved 663-record baselines
    baselines_path = base_dir / "sft_data" / "baselines_663.json"
    baselines = json.loads(baselines_path.read_text(encoding="utf-8")) if baselines_path.exists() else {}
    sft_summary["baselines_663"] = baselines
    (out_dir / "summary_663.json").write_text(json.dumps(sft_summary, indent=2), encoding="utf-8")

    pct = lambda x: f"{x * 100:.2f}%"
    md: List[str] = [
        "# SOB SFT Results vs. Baselines (Exact Held-Out 663 Records)",
        "",
        "Held-out test split: 500 `text` + 105 `image` + 58 `audio` = 663 unseen records (`seed=42`). Unconstrained greedy decoding (`temperature=0.0`, `enable_thinking=False`, `max_tokens=2048`, `max_model_len=65536`).",
        "",
        "## Training Summary",
        "",
        "| Run | Base Model | Train Rows | Wall Time | Max VRAM | Final Train Loss | Best Val Loss |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tm in train_metas:
        md.append(
            f"| `{tm['run_name']}` | `{tm['model_id']}` | {tm['train_examples']} | {tm['train_wall_s']}s | "
            f"{tm['max_vram_gb']} GB | {tm['train_loss']:.4f} | {tm['best_metric']:.4f} |"
        )

    md.extend([
        "",
        "## Overall Before vs. After (N = 663)",
        "",
        "| Model | Strict Parse | Lenient Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Hit 2048 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, d in sft_summary["models"].items():
        m = d["overall"]
        md.append(f"| **{label} (SFT)** | {pct(m['strict_parse_rate'])} | {pct(m['lenient_parse_rate'])} | {pct(m['strict_schema_rate'])} | {pct(m['leaf_acc_cs'])} | {pct(m['exact_match_cs'])} | {pct(m['leaf_acc_ci'])} | {m['hit_2048_count']} |")
    for label, d in baselines.items():
        m = d["overall"]
        md.append(f"| `{label}` | {pct(m['strict_parse_rate'])} | {pct(m['lenient_parse_rate'])} | {pct(m['strict_schema_rate'])} | {pct(m['leaf_acc_cs'])} | {pct(m['exact_match_cs'])} | {pct(m['leaf_acc_ci'])} | - |")

    md.extend([
        "",
        "## By Modality — Leaf Acc (CS) / Strict Schema / Hit-2048",
        "",
        "| Model | Text (500) | Image (105) | Audio (58) |",
        "|---|---:|---:|---:|",
    ])
    for label, d in sft_summary["models"].items():
        t, i, a = d["by_modality"]["text"], d["by_modality"]["image"], d["by_modality"]["audio"]
        md.append(
            f"| **{label} (SFT)** | {pct(t['leaf_acc_cs'])} / {pct(t['strict_schema_rate'])} / {t['hit_2048_count']} | "
            f"{pct(i['leaf_acc_cs'])} / {pct(i['strict_schema_rate'])} / {i['hit_2048_count']} | "
            f"{pct(a['leaf_acc_cs'])} / {pct(a['strict_schema_rate'])} / {a['hit_2048_count']} |"
        )
    for label, d in baselines.items():
        t, i, a = d["by_modality"]["text"], d["by_modality"]["image"], d["by_modality"]["audio"]
        md.append(
            f"| `{label}` | {pct(t['leaf_acc_cs'])} / {pct(t['strict_schema_rate'])} / - | "
            f"{pct(i['leaf_acc_cs'])} / {pct(i['strict_schema_rate'])} / - | "
            f"{pct(a['leaf_acc_cs'])} / {pct(a['strict_schema_rate'])} / - |"
        )

    md.extend([
        "",
        "## SFT Models by Schema Complexity (N = 663)",
        "",
        "| Model | Complexity | N | Strict Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Hit 2048 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, d in sft_summary["models"].items():
        for comp in ["medium", "hard"]:
            m = d["by_schema_complexity"][comp]
            md.append(
                f"| **{label}** | {comp} | {m['n']} | {pct(m['strict_parse_rate'])} | "
                f"{pct(m['strict_schema_rate'])} | {pct(m['leaf_acc_cs'])} | {pct(m['exact_match_cs'])} | {m['hit_2048_count']} |"
            )

    (out_dir / "summary_663.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved unified results to {out_dir / 'summary_663.md'}")
