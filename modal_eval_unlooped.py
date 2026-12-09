import json
import re
import statistics
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

MODELS = [
    "RikiyaT/Qwen3.5-0.8B-weight-space-programming",
    "occ-ai/Qwen3.5-0.8B-Unloop",
]
MAX_MODEL_LEN = 65536
MAX_NEW_TOKENS = 2048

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

# Reference baseline metrics from summary (1).md (Qwen/Qwen3.5-0.8B on L4, max_model_len=65536)
BASE_REF = {
    "overall": ("90.29%", "90.29%", "83.25%", "83.25%", "35.18%", "16.14%", "36.95%", "17.96%", "0.633s", 0, 67, 0),
    "text": ("97.20%", "97.20%", "90.60%", "90.60%", "67.83%", "24.20%", "69.40%", "27.20%", "0.633s", 0, 9, 0),
    "image": ("92.82%", "92.82%", "87.56%", "87.56%", "40.16%", "5.74%", "42.30%", "5.74%", "0.633s", 0, 9, 0),
    "audio": ("55.65%", "55.65%", "43.48%", "43.48%", "4.32%", "0.00%", "5.71%", "0.00%", "0.633s", 0, 49, 0),
    "medium": ("96.40%", "96.40%", "95.95%", "95.95%", "61.59%", "31.53%", "63.96%", "35.14%", "0.633s", 0, 6, 0),
    "hard": ("88.04%", "88.04%", "78.57%", "78.57%", "32.54%", "10.47%", "34.25%", "11.63%", "0.633s", 0, 61, 0),
    "text_easy": ("98.00%", "98.00%", "91.33%", "91.33%", "68.46%", "18.67%", "70.25%", "22.00%", "0.633s", 0, 2, 0),
    "text_medium": ("96.80%", "96.80%", "91.20%", "91.20%", "67.53%", "26.80%", "69.13%", "30.40%", "0.633s", 0, 5, 0),
    "text_hard": ("97.00%", "97.00%", "88.00%", "88.00%", "67.41%", "26.00%", "68.53%", "27.00%", "0.633s", 0, 2, 0),
}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "transformers", "huggingface_hub", "torch", "accelerate")
    .env({"HF_HOME": "/cache/hf"})
)

vol = modal.Volume.from_name("sob-hf-cache", create_if_missing=True)
app = modal.App("sob-eval-unlooped-08b")


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def format_prompt(tokenizer: Any, record: Dict[str, Any], max_prompt_tokens: int) -> Tuple[str, int, bool]:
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


@app.function(gpu="L4", image=image, volumes={"/cache": vol}, timeout=2400)
def eval_model(model_id: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"[{model_id}] Loading tokenizer and vLLM (max_model_len={MAX_MODEL_LEN})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    llm_kwargs: Dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "max_model_len": MAX_MODEL_LEN,
        "gpu_memory_utilization": 0.90,
        "language_model_only": True,
    }
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("language_model_only", None)
        llm = LLM(**llm_kwargs)

    max_prompt_tokens = MAX_MODEL_LEN - MAX_NEW_TOKENS - 32
    prompts: List[str] = []
    prompt_lens: List[int] = []
    trunc_flags: List[bool] = []
    for rec in records:
        p, plen, trunc = format_prompt(tokenizer, rec, max_prompt_tokens=max_prompt_tokens)
        prompts.append(p)
        prompt_lens.append(plen)
        trunc_flags.append(trunc)

    print(f"[{model_id}] Running vLLM generate on {len(prompts)} prompts...")
    t0 = time.perf_counter()
    outputs = llm.generate(
        prompts,
        SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS),
        use_tqdm=False,
    )
    wall_time_s = time.perf_counter() - t0
    per_rec_fallback = wall_time_s / max(1, len(records))
    print(f"[{model_id}] Finished {len(records)} records in {wall_time_s:.1f}s")

    results: List[Dict[str, Any]] = []
    for rec, out, plen, trunc in zip(records, outputs, prompt_lens, trunc_flags):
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
            "model_id": model_id,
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

    vol.commit()
    return {"model_id": model_id, "wall_time_s": round(wall_time_s, 2), "results": results}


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
    hit_2048 = sum(
        1 for r in rows if (r.get("generated_tokens", 0) >= 2048) or (r.get("finish_reason") == "length")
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
        "total_matched_cs": m_cs,
        "total_matched_ci": m_ci,
        "median_latency_s": statistics.median(lats) if lats else 0.0,
        "think_count": sum(1 for r in rows if r["has_think"]),
        "hit_2048_count": hit_2048,
        "truncated_count": sum(1 for r in rows if r.get("truncated", False)),
    }


def load_sample_records(base_dir: Path) -> List[Dict[str, Any]]:
    import pandas as pd
    import pyarrow.parquet as pq

    manifest_path = base_dir / "benchmark_results" / "sample_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    items = manifest["records"] if isinstance(manifest, dict) and "records" in manifest else manifest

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
            qdiff = str(row["question_difficulty"]) if has_qdiff and pd.notna(row["question_difficulty"]) else None
            lookup[(modality, rid)] = {
                "record_id": rid,
                "modality": modality,
                "schema_complexity": str(row["schema_complexity"]),
                "question_difficulty": qdiff,
                "context": str(row["context"]),
                "question": str(row["question"]),
                "json_schema": str(row["json_schema"]),
                "validated_output": str(row["validated_output"]),
            }

    records = [lookup[(it["modality"], str(it["record_id"]))] for it in items]
    assert len(records) == 824, f"Expected 824 records, got {len(records)}"
    return records


def fmt_row(label: str, slice_name: str, m: Dict[str, Any]) -> str:
    pct = lambda x: f"{x * 100:.2f}%"
    return (
        f"| `{label}` | {slice_name} | {m['n']} | {pct(m['strict_parse_rate'])} | "
        f"{pct(m['lenient_parse_rate'])} | {pct(m['strict_schema_rate'])} | {pct(m['lenient_schema_rate'])} | "
        f"{pct(m['leaf_acc_cs'])} | {pct(m['exact_match_cs'])} | {pct(m['leaf_acc_ci'])} | "
        f"{pct(m['exact_match_ci'])} | {m['median_latency_s']:.3f}s | {m['think_count']} | "
        f"{m['hit_2048_count']} | {m['truncated_count']} |"
    )


def fmt_ref(slice_key: str, slice_name: str, n: int) -> str:
    sp, lp, ss, ls, lcs, emcs, lci, emci, lat, th, h2048, tr = BASE_REF[slice_key]
    return (
        f"| `Qwen/Qwen3.5-0.8B` (base) | {slice_name} | {n} | {sp} | {lp} | {ss} | {ls} | "
        f"{lcs} | {emcs} | {lci} | {emci} | {lat} | {th} | {h2048} | {tr} |"
    )


@app.local_entrypoint()
def main() -> None:
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "benchmark_results" / "unlooped"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_sample_records(base_dir)
    rec_lookup = {(r["modality"], r["record_id"]): r for r in records}
    print(f"Loaded {len(records)} records from sample_manifest.json. Dispatching 2 parallel Modal L4 jobs...")

    # Strip validated_output/json_schema before sending? No, records are small enough (~6 MB total) and fast.
    payloads = list(eval_model.starmap([(m, records) for m in MODELS]))

    summary: Dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}

    for payload in payloads:
        model_id = payload["model_id"]
        scored_rows: List[Dict[str, Any]] = []
        jsonl_path = out_dir / f"{model_slug(model_id)}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in payload["results"]:
                src = rec_lookup[(r["modality"], r["record_id"])]
                sc = score_prediction(r["raw_output"], src["json_schema"], src["validated_output"])
                entry = {**r, **sc}
                scored_rows.append(entry)
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        by_mod = {
            mod: aggregate_metrics([x for x in scored_rows if x["modality"] == mod])
            for mod in ["text", "image", "audio"]
        }
        by_comp = {
            comp: aggregate_metrics([x for x in scored_rows if x["schema_complexity"] == comp])
            for comp in ["medium", "hard"]
        }
        text_rows = [x for x in scored_rows if x["modality"] == "text"]
        by_qdiff = {
            qd: aggregate_metrics([x for x in text_rows if x.get("question_difficulty") == qd])
            for qd in ["easy", "medium", "hard"]
        }
        p_lens = [x["prompt_tokens"] for x in scored_rows]
        g_lens = [x["generated_tokens"] for x in scored_rows]
        summary["models"][model_id] = {
            "wall_time_s": payload["wall_time_s"],
            "prompt_tokens_min_med_max": [min(p_lens), int(statistics.median(p_lens)), max(p_lens)],
            "generated_tokens_min_med_max": [min(g_lens), int(statistics.median(g_lens)), max(g_lens)],
            "overall": aggregate_metrics(scored_rows),
            "by_modality": by_mod,
            "by_schema_complexity": by_comp,
            "by_question_difficulty_text": by_qdiff,
        }

    header = "| Model | Slice | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Med Latency | `<think>` | Hit 2048 Toks | Truncated |"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"

    md: List[str] = [
        "# SOB Unlooped Qwen3.5-0.8B Evaluation vs Base Baseline",
        "",
        "Settings: `interfaze-ai/sob` 824-record stratified sample (`seed=42`), NVIDIA L4 (`bfloat16`, `vllm`), `temperature=0.0`, `max_tokens=2048`, `max_model_len=65536`, `enable_thinking=False`, unconstrained (no guided JSON).",
        "",
        "## Overall Results",
        "",
        header,
        sep,
        fmt_ref("overall", "overall", 824),
    ]
    for m in MODELS:
        md.append(fmt_row(m, "overall", summary["models"][m]["overall"]))

    md.extend(["", "## By Modality", "", header, sep])
    for mod, n in [("text", 500), ("image", 209), ("audio", 115)]:
        md.append(fmt_ref(mod, mod, n))
        for m in MODELS:
            md.append(fmt_row(m, mod, summary["models"][m]["by_modality"][mod]))

    md.extend(["", "## By Schema Complexity", "", header, sep])
    for comp, n in [("medium", 222), ("hard", 602)]:
        md.append(fmt_ref(comp, comp, n))
        for m in MODELS:
            md.append(fmt_row(m, comp, summary["models"][m]["by_schema_complexity"][comp]))

    md.extend(["", "## By Question Difficulty (Text Only)", "", header, sep])
    for qd, n in [("easy", 150), ("medium", 250), ("hard", 100)]:
        md.append(fmt_ref(f"text_{qd}", qd, n))
        for m in MODELS:
            md.append(fmt_row(m, qd, summary["models"][m]["by_question_difficulty_text"][qd]))

    md.extend(["", "## Run Wall Times & Token Stats", ""])
    for m in MODELS:
        d = summary["models"][m]
        md.append(
            f"- `{m}`: wall_time={d['wall_time_s']}s | prompt_tokens min/med/max={d['prompt_tokens_min_med_max']} | output_tokens min/med/max={d['generated_tokens_min_med_max']}"
        )

    md_text = "\n".join(md) + "\n"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")
    print(f"Saved results to {out_dir / 'summary.md'}")
