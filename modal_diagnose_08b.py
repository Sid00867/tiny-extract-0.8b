import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_MODEL_LEN = 32768
SEED = 42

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

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "transformers", "huggingface_hub", "torch", "accelerate")
    .env({"HF_HOME": "/cache/hf"})
)

vol = modal.Volume.from_name("sob-hf-cache", create_if_missing=True)
app = modal.App("sob-diagnose-qwen35-08b")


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


@app.function(gpu="L4", image=image, volumes={"/cache": vol}, timeout=900)
def run_diagnostic(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    llm_kwargs = {
        "model": MODEL_ID,
        "dtype": "bfloat16",
        "max_model_len": MAX_MODEL_LEN,
        "gpu_memory_utilization": 0.90,
        "language_model_only": True,
        "enforce_eager": True,
    }
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("language_model_only", None)
        llm = LLM(**llm_kwargs)

    # Pass 1: greedy max_tokens=2048
    max_prompt_2048 = MAX_MODEL_LEN - 2048 - 32
    prompts_2048: List[str] = []
    prompt_lens_2048: List[int] = []
    trunc_2048: List[bool] = []
    for rec in records:
        p, plen, trunc = format_prompt(tokenizer, rec, max_prompt_tokens=max_prompt_2048)
        prompts_2048.append(p)
        prompt_lens_2048.append(plen)
        trunc_2048.append(trunc)

    outputs_2048 = llm.generate(
        prompts_2048,
        SamplingParams(temperature=0.0, max_tokens=2048),
        use_tqdm=False,
    )

    results: List[Dict[str, Any]] = []
    hit_indices: List[int] = []
    for idx, (rec, out, plen, trunc) in enumerate(zip(records, outputs_2048, prompt_lens_2048, trunc_2048)):
        comp = out.outputs[0]
        gen_toks = len(comp.token_ids)
        finish_reason = getattr(comp, "finish_reason", None)
        hit = (gen_toks >= 2048) or (finish_reason == "length")
        if hit:
            hit_indices.append(idx)
        results.append({
            "modality": rec["modality"],
            "record_id": rec["record_id"],
            "schema_complexity": rec["schema_complexity"],
            "gt_chars": len(rec["validated_output"]),
            "prompt_tokens": plen,
            "truncated_2048": trunc,
            "gen_tokens_2048": gen_toks,
            "finish_reason_2048": finish_reason,
            "hit_2048": hit,
            "raw_2048": comp.text,
            "prompt_tokens_4096": None,
            "truncated_4096": None,
            "gen_tokens_4096": None,
            "finish_reason_4096": None,
            "raw_4096": None,
        })

    # Pass 2: re-run hit_2048 cases with max_tokens=4096
    if hit_indices:
        max_prompt_4096 = MAX_MODEL_LEN - 4096 - 32
        prompts_4096: List[str] = []
        prompt_lens_4096: List[int] = []
        trunc_4096: List[bool] = []
        for idx in hit_indices:
            p, plen, trunc = format_prompt(tokenizer, records[idx], max_prompt_tokens=max_prompt_4096)
            prompts_4096.append(p)
            prompt_lens_4096.append(plen)
            trunc_4096.append(trunc)

        outputs_4096 = llm.generate(
            prompts_4096,
            SamplingParams(temperature=0.0, max_tokens=4096),
            use_tqdm=False,
        )
        for idx, out, plen, trunc in zip(hit_indices, outputs_4096, prompt_lens_4096, trunc_4096):
            comp = out.outputs[0]
            results[idx]["prompt_tokens_4096"] = plen
            results[idx]["truncated_4096"] = trunc
            results[idx]["gen_tokens_4096"] = len(comp.token_ids)
            results[idx]["finish_reason_4096"] = getattr(comp, "finish_reason", None)
            results[idx]["raw_4096"] = comp.text

    vol.commit()
    return {"model_id": MODEL_ID, "total": len(results), "hit_2048_count": len(hit_indices), "results": results}


def sample_diagnostic_records(base_dir: Path) -> List[Dict[str, Any]]:
    import pandas as pd
    import pyarrow.parquet as pq

    records: List[Dict[str, Any]] = []

    # 20 audio rows sampled across context length quartiles
    audio_df = pq.read_table(base_dir / "audio" / "train-00000-of-00001.parquet").to_pandas()
    audio_df = audio_df.assign(_ctx_len=audio_df["context"].astype(str).str.len())
    audio_df["_q"] = pd.qcut(audio_df["_ctx_len"], q=4, labels=False)
    audio_parts = [grp.sample(n=5, random_state=SEED) for _, grp in audio_df.groupby("_q", sort=True)]
    audio_sample = pd.concat(audio_parts).sample(frac=1.0, random_state=SEED)
    for _, row in audio_sample.iterrows():
        records.append({
            "modality": "audio",
            "record_id": str(row["record_id"]),
            "schema_complexity": str(row["schema_complexity"]),
            "context": str(row["context"]),
            "question": str(row["question"]),
            "json_schema": str(row["json_schema"]),
            "validated_output": str(row["validated_output"]),
        })

    # 5 image rows
    image_df = pq.read_table(base_dir / "image" / "train-00000-of-00001.parquet").to_pandas()
    for _, row in image_df.sample(n=5, random_state=SEED).iterrows():
        records.append({
            "modality": "image",
            "record_id": str(row["record_id"]),
            "schema_complexity": str(row["schema_complexity"]),
            "context": str(row["context"]),
            "question": str(row["question"]),
            "json_schema": str(row["json_schema"]),
            "validated_output": str(row["validated_output"]),
        })

    # 5 text rows
    text_df = pq.read_table(base_dir / "data" / "test-00000-of-00001.parquet").to_pandas()
    for _, row in text_df.sample(n=5, random_state=SEED).iterrows():
        records.append({
            "modality": "text",
            "record_id": str(row["record_id"]),
            "schema_complexity": str(row["schema_complexity"]),
            "context": str(row["context"]),
            "question": str(row["question"]),
            "json_schema": str(row["json_schema"]),
            "validated_output": str(row["validated_output"]),
        })

    return records


def can_strict_parse(raw: Optional[str]) -> bool:
    if not raw:
        return False
    try:
        json.loads(raw)
        return True
    except Exception:
        return False


def write_diagnosis_report(payload: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "qwen35_08b_diag.jsonl"
    report_path = out_dir / "diagnosis_report.md"

    results = payload["results"]
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = [
        f"# Qwen3.5-0.8B Raw-Output Diagnosis ({payload['total']} records)",
        "",
        "## Hit-2048 Summary by Modality",
        "",
        "| Modality | N | Hit 2048 | Strict JSON (2048) | Truncated Input |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for mod in ["audio", "image", "text"]:
        sub = [r for r in results if r["modality"] == mod]
        hits = sum(1 for r in sub if r["hit_2048"])
        strict_ok = sum(1 for r in sub if can_strict_parse(r["raw_2048"]))
        trunc = sum(1 for r in sub if r["truncated_2048"])
        lines.append(f"| {mod} | {len(sub)} | {hits} | {strict_ok} | {trunc} |")

    hit_rows = [r for r in results if r["hit_2048"]]
    lines.extend(["", f"## Detailed Inspection of Hit-2048 Cases ({len(hit_rows)})", ""])

    if not hit_rows:
        lines.append("No records hit 2048 tokens.")
    else:
        for i, r in enumerate(hit_rows, 1):
            p2048 = can_strict_parse(r["raw_2048"])
            p4096 = can_strict_parse(r["raw_4096"])
            raw2 = r["raw_2048"] or ""
            raw4 = r["raw_4096"] or ""
            lines.extend([
                f"### {i}. `{r['modality']}` | `{r['record_id'][:12]}` ({r['schema_complexity']})",
                f"- `prompt_tokens`: {r['prompt_tokens']} (truncated={r['truncated_2048']}) | `gt_chars`: {r['gt_chars']}",
                f"- **2048 pass**: `gen_tokens={r['gen_tokens_2048']}`, `finish_reason={r['finish_reason_2048']}`, `strict_json={p2048}`",
                f"- **4096 pass**: `gen_tokens={r['gen_tokens_4096']}`, `finish_reason={r['finish_reason_4096']}`, `strict_json={p4096}`",
                "",
                "**First 300 chars (`raw_2048`):**",
                "```text",
                raw2[:300],
                "```",
                "**Last 500 chars (`raw_2048`):**",
                "```text",
                raw2[-500:],
                "```",
                "**Last 300 chars (`raw_4096`):**",
                "```text",
                raw4[-300:],
                "```",
                "",
            ])

    report_path.write_text("\n".join(lines), encoding="utf-8")


@app.local_entrypoint()
def main() -> None:
    base_dir = Path(__file__).resolve().parent
    records = sample_diagnostic_records(base_dir)
    print(f"Sampled {len(records)} diagnostic records (20 audio, 5 image, 5 text). Submitting to Modal L4...")
    payload = run_diagnostic.remote(records)
    out_dir = base_dir / "diagnostic_results"
    write_diagnosis_report(payload, out_dir)
    print(
        f"Done: {payload['hit_2048_count']}/{payload['total']} hit 2048 tokens. "
        f"Saved to {out_dir / 'diagnosis_report.md'}"
    )
