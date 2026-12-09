#!/usr/bin/env python3
"""Standalone Phase 2 SFT & Eval CLI script for Qwen/Qwen3.5-0.8B on SOB v2.

Designed for Google Colab CLI execution (`colab run` / `colab exec`) with parity
to `modal_sft_qwen35.py` and `colab_sft_v2_qwen35.ipynb`.
"""

import argparse
import gc
import inspect
import json
import math
import os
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

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODALITY_WEIGHTS: Dict[str, float] = {"text": 1.0, "image": 2.5, "audio": 3.0}

EVAL_MAX_MODEL_LEN = 65536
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


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def detect_gpu_tier() -> Tuple[str, str, int, str, float]:
    """Require an A100/H100/L40S/L40 or L4/A10G GPU; raise RuntimeError on any other device."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Expected A100/H100/L40S/L40 or L4/A10G. Stopping immediately.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    upper = gpu_name.upper()
    if any(k in upper for k in ("A100", "H100", "L40S", "L40")) or vram_gb >= 40.0:
        tier = next((k for k in ("A100", "H100", "L40S", "L40") if k in upper), "HIGH_VRAM")
        return tier, gpu_name, 24576, "adamw_torch_fused", vram_gb
    if any(k in upper for k in ("L4", "A10G")):
        tier = "L4" if "L4" in upper else "A10G"
        return tier, gpu_name, 16384, "paged_adamw_8bit", vram_gb
    raise RuntimeError(
        f"Unsupported GPU ({gpu_name}, {vram_gb:.1f} GB). Expected A100/H100/L40S/L40 or L4/A10G. Stopping immediately."
    )


def load_model_bf16(model_id_or_path: str, device_map: Optional[str] = None) -> Any:
    """Load Qwen3.5 LM/VLM weights in bfloat16 with SDPA attention."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
    }
    if device_map is not None:
        kwargs["device_map"] = device_map

    try:
        return AutoModelForImageTextToText.from_pretrained(model_id_or_path, **kwargs)
    except Exception as e:
        print(f"AutoModelForImageTextToText fallback ({e}); using AutoModelForCausalLM")
        return AutoModelForCausalLM.from_pretrained(model_id_or_path, **kwargs)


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


def encode_sft_example(
    tokenizer: Any,
    record: Dict[str, Any],
    max_seq_len: int,
) -> Dict[str, Any]:
    eos = tokenizer.eos_token or "<|im_end|>"
    target_text = record["validated_output"] + eos
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    # Preserve full target_ids; truncate only context if total exceeds max_seq_len
    max_prompt_tokens = max(128, max_seq_len - len(target_ids))
    prompt, _, truncated = format_eval_prompt(tokenizer, record, max_prompt_tokens=max_prompt_tokens)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_seq_len:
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
        "modality": record["modality"],
        "sample_weight": float(MODALITY_WEIGHTS.get(record["modality"], 1.0)),
    }


def build_trainer(
    model_id: str,
    run_name: str,
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    run_dir: Path,
    max_seq_len: int,
    optim: str,
    smoke: bool = False,
):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset
    from transformers import AutoTokenizer, Trainer, TrainingArguments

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
            batch_ids, batch_mask, batch_labels, batch_weights = [], [], [], []
            for f in features:
                pad_n = max_len - len(f["input_ids"])
                batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
                batch_mask.append(f["attention_mask"] + [0] * pad_n)
                batch_labels.append(f["labels"] + [-100] * pad_n)
                batch_weights.append(float(f.get("sample_weight", 1.0)))
            return {
                "input_ids": torch.tensor(batch_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
                "labels": torch.tensor(batch_labels, dtype=torch.long),
                "sample_weight": torch.tensor(batch_weights, dtype=torch.float32),
            }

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

                if model.training and "sample_weight" in inputs:
                    per_tok_loss = F.cross_entropy(active_logits, active_labels, reduction="none")
                    sample_w = inputs["sample_weight"].to(device=active_logits.device, dtype=torch.float32)
                    active_weights = sample_w.unsqueeze(1).expand_as(shift_labels)[active_mask]
                    weighted_sum = (per_tok_loss * active_weights).sum()
                    denom = num_items_in_batch if num_items_in_batch is not None else active_labels.numel()
                    loss = weighted_sum / denom
                else:
                    # Keep validation loss unweighted for apples-to-apples Phase 1 comparison
                    if num_items_in_batch is not None:
                        loss = F.cross_entropy(active_logits, active_labels, reduction="sum") / num_items_in_batch
                    else:
                        loss = F.cross_entropy(active_logits, active_labels, reduction="mean")

            return (loss, outputs) if return_outputs else loss

    label = "smoke" if smoke else run_name
    print(f"[{label}] Loading tokenizer & model {model_id} (MAX_SEQ_LEN={max_seq_len}, OPTIM={optim})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_model_bf16(model_id)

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
    print(f"[{label}] Params: trainable={trainable_cnt:,}, frozen_vision={frozen_cnt:,}")

    t_enc = time.perf_counter()
    train_items = [encode_sft_example(tokenizer, r, max_seq_len) for r in train_recs]
    val_items = [encode_sft_example(tokenizer, r, max_seq_len) for r in val_recs]

    train_trunc = sum(1 for x in train_items if x["truncated"])
    trunc_by_mod = Counter(x["modality"] for x in train_items if x["truncated"])
    max_train_tok = max(x["length"] for x in train_items)
    print(
        f"[{label}] Tokenized train={len(train_items)} (truncated={train_trunc} {dict(trunc_by_mod)}, "
        f"max_len={max_train_tok}), val={len(val_items)} in {time.perf_counter() - t_enc:.1f}s"
    )

    eval_datasets: Dict[str, Dataset] = {"all": ListDataset(val_items)}
    for mod in ("text", "image", "audio"):
        sub = [x for x in val_items if x["modality"] == mod]
        if sub:
            eval_datasets[mod] = ListDataset(sub)

    total_steps = 20 if smoke else max(1, math.ceil(len(train_items) / 16) * 2)
    warmup_steps = 1 if smoke else max(1, int(0.05 * total_steps))

    common_args: Dict[str, Any] = {
        "output_dir": str(run_dir),
        "bf16": True,
        "optim": optim,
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
        "group_by_length": False,
        "logging_steps": 5 if smoke else 10,
        "report_to": "none",
        "seed": 42,
        "dataloader_num_workers": 0,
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
            "eval_steps": 200,
            "save_strategy": "steps",
            "save_steps": 200,
            "save_total_limit": 2,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_all_loss",
            "greater_is_better": False,
        }

    valid_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    dropped = [k for k in ta_kwargs if k not in valid_params]
    if dropped:
        print(f"[{label}] Dropped unsupported TrainingArguments keys: {dropped}")
    args = TrainingArguments(**{k: v for k, v in ta_kwargs.items() if k in valid_params})

    trainer = CompletionOnlyTrainer(
        model=model,
        args=args,
        train_dataset=ListDataset(train_items),
        eval_dataset=eval_datasets,
        data_collator=SFTCollator(tokenizer.pad_token_id),
    )
    return trainer, model, tokenizer, train_items, train_trunc, max_train_tok


def run_smoke(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    run_name: str,
    max_seq_len: int,
    optim: str,
) -> None:
    import torch

    smoke_dir = Path("/tmp/sob_smoke")
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    audio_sorted = sorted(
        [r for r in train_records if r["modality"] == "audio"],
        key=lambda x: len(x["context"]),
        reverse=True,
    )
    smoke_train = (
        audio_sorted[:2]
        + [r for r in train_records if r["modality"] == "image"][:10]
        + [r for r in train_records if r["modality"] == "text"][:20]
    )
    smoke_val = (
        [r for r in val_records if r["modality"] == "text"][:8]
        + [r for r in val_records if r["modality"] == "image"][:4]
        + [r for r in val_records if r["modality"] == "audio"][:4]
    )

    torch.cuda.reset_peak_memory_stats()
    trainer, model, tok, _, _, max_tok = build_trainer(
        MODEL_ID, run_name, smoke_train, smoke_val, smoke_dir, max_seq_len, optim, smoke=True
    )
    out = trainer.train()
    ev = trainer.evaluate()
    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    assert math.isfinite(float(out.training_loss)), f"Non-finite smoke train_loss: {out.training_loss}"
    assert math.isfinite(float(ev["eval_all_loss"])), f"Non-finite smoke eval_all_loss: {ev}"

    print(
        f"[SMOKE PASSED] max_tokens={max_tok}, peak_vram={vram:.2f} GB, "
        f"train_loss={out.training_loss:.4f}, eval_all={ev['eval_all_loss']:.4f}, "
        f"eval_text={ev.get('eval_text_loss'):.4f}, "
        f"eval_image={ev.get('eval_image_loss'):.4f}, "
        f"eval_audio={ev.get('eval_audio_loss'):.4f}"
    )

    del trainer, model, tok
    gc.collect()
    torch.cuda.empty_cache()


def run_train(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    out_dir: Path,
    run_name: str,
    gpu_tier: str,
    gpu_name: str,
    max_seq_len: int,
    optim: str,
) -> None:
    import torch
    from transformers import AutoProcessor
    from transformers.trainer_utils import get_last_checkpoint

    run_dir = out_dir / "checkpoints" / run_name
    best_dir = run_dir / "best"
    results_dir = out_dir / "results"
    run_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt = get_last_checkpoint(str(run_dir)) if run_dir.exists() else None
    if (best_dir / "config.json").exists() and last_ckpt is None:
        print(f"Found completed best checkpoint at {best_dir} and no active checkpoint; skipping train.")
        return

    torch.cuda.reset_peak_memory_stats()
    trainer, model, tokenizer, train_items, train_trunc, max_train_tok = build_trainer(
        MODEL_ID, run_name, train_records, val_records, run_dir, max_seq_len, optim, smoke=False
    )

    if last_ckpt is not None:
        print(f"[{run_name}] Resuming training from checkpoint: {last_ckpt}")
    else:
        print(f"[{run_name}] Starting fresh 2-epoch SFT run...")

    t0 = time.perf_counter()
    train_out = trainer.train(resume_from_checkpoint=last_ckpt)
    train_wall_s = time.perf_counter() - t0
    final_eval = trainer.evaluate()

    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    try:
        AutoProcessor.from_pretrained(MODEL_ID).save_pretrained(str(best_dir))
    except Exception as e:
        print(f"[{run_name}] Note: AutoProcessor save skipped ({e})")

    # Remove rolling step checkpoints once best/ is saved
    for sub in run_dir.iterdir():
        if sub.is_dir() and sub.name.startswith("checkpoint-"):
            shutil.rmtree(sub, ignore_errors=True)

    max_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    train_meta = {
        "model_id": MODEL_ID,
        "run_name": run_name,
        "gpu_tier": gpu_tier,
        "gpu_name": gpu_name,
        "optim": optim,
        "max_seq_len": max_seq_len,
        "modality_weights": MODALITY_WEIGHTS,
        "best_dir": str(best_dir),
        "train_examples": len(train_items),
        "train_truncated": train_trunc,
        "max_train_tokens": max_train_tok,
        "train_wall_s": round(train_wall_s, 1),
        "train_loss": float(train_out.training_loss),
        "best_metric": getattr(trainer.state, "best_metric", None),
        "best_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "final_eval": {k: float(v) for k, v in final_eval.items() if isinstance(v, (int, float))},
        "max_vram_gb": round(max_vram_gb, 2),
        "log_history": trainer.state.log_history,
    }
    (results_dir / f"{run_name}_train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
    print(
        f"[TRAIN DONE] {run_name}: wall={train_meta['train_wall_s']}s, "
        f"train_loss={train_meta['train_loss']:.4f}, best_eval_all={train_meta['best_metric']}, "
        f"max_vram={train_meta['max_vram_gb']} GB | saved to {best_dir}"
    )

    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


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
        "median_latency_s": statistics.median(lats) if lats else 0.0,
        "think_count": sum(1 for r in rows if r["has_think"]),
        "hit_max_tokens_count": hit_max,
        "truncated_count": sum(1 for r in rows if r.get("truncated", False)),
    }


def run_eval(test_records: List[Dict[str, Any]], out_dir: Path, run_name: str) -> None:
    import torch
    from transformers import AutoTokenizer

    best_dir = out_dir / "checkpoints" / run_name / "best"
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if not (best_dir / "config.json").exists():
        raise FileNotFoundError(f"Trained checkpoint not found at {best_dir}")
    assert len(test_records) == 663, f"Expected 663 test records, got {len(test_records)}"

    tokenizer = AutoTokenizer.from_pretrained(str(best_dir))
    max_prompt_tokens = EVAL_MAX_MODEL_LEN - EVAL_MAX_NEW_TOKENS - 32
    partial_path = results_dir / f"{run_name}.preds_partial.jsonl"

    existing_preds: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if partial_path.exists():
        for row in load_jsonl(partial_path):
            existing_preds[(row["modality"], str(row["record_id"]))] = row
        print(f"Resuming eval from {len(existing_preds)}/663 predictions in {partial_path}")

    used_vllm = False
    t_eval_start = time.perf_counter()

    if len(existing_preds) < len(test_records):
        pending = [r for r in test_records if (r["modality"], str(r["record_id"])) not in existing_preds]
        try:
            from vllm import LLM, SamplingParams

            print(f"Running vLLM eval from {best_dir} (max_model_len={EVAL_MAX_MODEL_LEN}, max_tokens={EVAL_MAX_NEW_TOKENS})...")
            llm_kwargs: Dict[str, Any] = {
                "model": str(best_dir),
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

            prompts, prompt_lens, trunc_flags = [], [], []
            for rec in pending:
                p, plen, trunc = format_eval_prompt(tokenizer, rec, max_prompt_tokens=max_prompt_tokens)
                prompts.append(p)
                prompt_lens.append(plen)
                trunc_flags.append(trunc)

            t0 = time.perf_counter()
            outputs = llm.generate(
                prompts,
                SamplingParams(temperature=0.0, max_tokens=EVAL_MAX_NEW_TOKENS),
                use_tqdm=True,
            )
            fallback_lat = (time.perf_counter() - t0) / max(1, len(pending))
            for rec, out, plen, trunc in zip(pending, outputs, prompt_lens, trunc_flags):
                comp = out.outputs[0]
                existing_preds[(rec["modality"], str(rec["record_id"]))] = {
                    "label": run_name,
                    "ckpt_path": str(best_dir),
                    "record_id": str(rec["record_id"]),
                    "modality": rec["modality"],
                    "schema_complexity": rec["schema_complexity"],
                    "question_difficulty": rec.get("question_difficulty"),
                    "prompt_tokens": plen,
                    "generated_tokens": len(comp.token_ids),
                    "truncated": trunc,
                    "finish_reason": getattr(comp, "finish_reason", None),
                    "latency_s": round(fallback_lat, 4),
                    "raw_output": comp.text,
                }
            used_vllm = True
            del llm
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as vllm_err:
            print(f"vLLM unavailable or failed ({vllm_err}); falling back to Transformers greedy decode.")

        if not used_vllm:
            eval_model = load_model_bf16(str(best_dir), device_map="auto")
            eval_model.config.use_cache = True
            eval_model.eval()
            pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

            with partial_path.open("a", encoding="utf-8") as pf:
                for idx, rec in enumerate(pending, 1):
                    prompt, plen, trunc = format_eval_prompt(tokenizer, rec, max_prompt_tokens=max_prompt_tokens)
                    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(eval_model.device)
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        out_ids = eval_model.generate(
                            **enc,
                            do_sample=False,
                            max_new_tokens=EVAL_MAX_NEW_TOKENS,
                            pad_token_id=pad_id,
                        )
                    lat = time.perf_counter() - t0
                    gen_ids = out_ids[0][enc["input_ids"].shape[1]:]
                    entry = {
                        "label": run_name,
                        "ckpt_path": str(best_dir),
                        "record_id": str(rec["record_id"]),
                        "modality": rec["modality"],
                        "schema_complexity": rec["schema_complexity"],
                        "question_difficulty": rec.get("question_difficulty"),
                        "prompt_tokens": plen,
                        "generated_tokens": int(gen_ids.numel()),
                        "truncated": trunc,
                        "finish_reason": "length" if int(gen_ids.numel()) >= EVAL_MAX_NEW_TOKENS else "stop",
                        "latency_s": round(lat, 4),
                        "raw_output": tokenizer.decode(gen_ids, skip_special_tokens=True),
                    }
                    existing_preds[(rec["modality"], str(rec["record_id"]))] = entry
                    pf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    if idx % 25 == 0 or idx == len(pending):
                        pf.flush()
                        print(f"Eval progress: {len(existing_preds)}/663 saved ({idx}/{len(pending)} new)")

            del eval_model
            gc.collect()
            torch.cuda.empty_cache()

    eval_wall_s = round(time.perf_counter() - t_eval_start, 2)
    raw_results = [existing_preds[(r["modality"], str(r["record_id"]))] for r in test_records]
    test_lookup = {(r["modality"], str(r["record_id"])): r for r in test_records}

    scored_rows: List[Dict[str, Any]] = []
    with (results_dir / f"{run_name}.jsonl").open("w", encoding="utf-8") as f:
        for r in raw_results:
            src = test_lookup[(r["modality"], str(r["record_id"]))]
            sc = score_prediction(r["raw_output"], src["json_schema"], src["validated_output"])
            entry = {**r, **sc}
            scored_rows.append(entry)
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    train_meta_path = results_dir / f"{run_name}_train_meta.json"
    train_meta = json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.exists() else None
    summary = {
        "model": run_name,
        "eval_engine": "vllm" if used_vllm else "transformers",
        "eval_wall_s": eval_wall_s,
        "train_meta": train_meta,
        "overall": aggregate_metrics(scored_rows),
        "by_modality": {m: aggregate_metrics([x for x in scored_rows if x["modality"] == m]) for m in ["text", "image", "audio"]},
        "by_schema_complexity": {c: aggregate_metrics([x for x in scored_rows if x["schema_complexity"] == c]) for c in ["medium", "hard"]},
        "by_question_difficulty_text": {
            qd: aggregate_metrics([x for x in scored_rows if x["modality"] == "text" and x.get("question_difficulty") == qd])
            for qd in ["easy", "medium", "hard"]
        },
    }
    (results_dir / "summary_663.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pct = lambda x: f"{x * 100:.2f}%"
    o = summary["overall"]
    t = summary["by_modality"]["text"]
    im = summary["by_modality"]["image"]
    au = summary["by_modality"]["audio"]
    md = [
        "# SOB v2 SFT Results (Held-Out 663 Records)",
        "",
        f"Model: `{run_name}` | Engine: `{summary['eval_engine']}` | Greedy decode (`max_new_tokens={EVAL_MAX_NEW_TOKENS}`)",
        "",
        "## Overall (N = 663)",
        "",
        "| Strict Parse | Lenient Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Hit Max Tok |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {pct(o['strict_parse_rate'])} | {pct(o['lenient_parse_rate'])} | {pct(o['strict_schema_rate'])} | {pct(o['leaf_acc_cs'])} | {pct(o['exact_match_cs'])} | {pct(o['leaf_acc_ci'])} | {o['hit_max_tokens_count']} |",
        "",
        "## By Modality",
        "",
        "| Modality | N | Strict Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Hit Max Tok |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| text | {t['n']} | {pct(t['strict_parse_rate'])} | {pct(t['strict_schema_rate'])} | {pct(t['leaf_acc_cs'])} | {pct(t['exact_match_cs'])} | {t['hit_max_tokens_count']} |",
        f"| image | {im['n']} | {pct(im['strict_parse_rate'])} | {pct(im['strict_schema_rate'])} | {pct(im['leaf_acc_cs'])} | {pct(im['exact_match_cs'])} | {im['hit_max_tokens_count']} |",
        f"| audio | {au['n']} | {pct(au['strict_parse_rate'])} | {pct(au['strict_schema_rate'])} | {pct(au['leaf_acc_cs'])} | {pct(au['exact_match_cs'])} | {au['hit_max_tokens_count']} |",
    ]
    md_text = "\n".join(md) + "\n"
    (results_dir / "summary_663.md").write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Saved scored predictions & summaries to {results_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SOB v2 Phase 2 SFT & Eval on Google Colab")
    p.add_argument("--mode", choices=["smoke", "train", "eval", "all"], default="all")
    p.add_argument("--data-dir", type=Path, default=Path("/content/sob_v2_data"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/sob_v2_sft"))
    p.add_argument("--run-name", type=str, default="sft-v2-base-08b")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gpu_tier, gpu_name, max_seq_len, optim, vram_gb = detect_gpu_tier()
    print(f"GPU tier={gpu_tier} ({gpu_name}, {vram_gb:.1f} GB) -> MAX_SEQ_LEN={max_seq_len}, OPTIM={optim}")

    train_records: Optional[List[Dict[str, Any]]] = None
    val_records: Optional[List[Dict[str, Any]]] = None
    if args.mode in ("smoke", "train", "all"):
        train_records = load_jsonl(args.data_dir / "train_v2.jsonl")
        val_records = load_jsonl(args.data_dir / "val_v2.jsonl")
        print(f"Loaded train_v2={len(train_records)}, val_v2={len(val_records)} from {args.data_dir}")

    if args.mode in ("smoke", "all"):
        assert train_records is not None and val_records is not None
        run_smoke(train_records, val_records, args.run_name, max_seq_len, optim)

    if args.mode in ("train", "all"):
        assert train_records is not None and val_records is not None
        run_train(
            train_records, val_records, args.out_dir, args.run_name, gpu_tier, gpu_name, max_seq_len, optim
        )

    if args.mode in ("eval", "all"):
        test_records = load_jsonl(args.data_dir / "test_663_resolved.jsonl")
        print(f"Loaded test_663={len(test_records)} from {args.data_dir}")
        run_eval(test_records, args.out_dir, args.run_name)


if __name__ == "__main__":
    main()
