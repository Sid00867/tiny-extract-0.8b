import argparse
import asyncio
import json
import math
import os
import re
import statistics
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import jsonschema
import pandas as pd
import pyarrow.parquet as pq

MODELS = [
    "qwen/qwen3.5-9b",
    "mistralai/ministral-8b-2512",
    "qwen/qwen3-vl-8b-instruct",
    "nvidia/nemotron-3-nano-30b-a3b",
]

# Fallback pricing ($ per token) if OpenRouter omits usage.cost
FALLBACK_RATES = {
    "qwen/qwen3.5-9b": {"prompt": 0.000000085, "completion": 0.000000125},
    "mistralai/ministral-8b-2512": {"prompt": 0.00000015, "completion": 0.00000015},
    "qwen/qwen3-vl-8b-instruct": {"prompt": 0.00000025, "completion": 0.00000075},
    "nvidia/nemotron-3-nano-30b-a3b": {"prompt": 0.00000006, "completion": 0.00000024},
}

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
BUDGET_CAP_USD = 3.50
SEED = 42
MAX_CONCURRENCY = 16
TIMEOUT_SECONDS = 120.0
MAX_RETRIES = 4
MAX_TOKENS = 2048

SYSTEM_PROMPT = (
    "You are a precise structured information extraction assistant. "
    "Extract the requested information from the provided context and return ONLY a raw, valid JSON object "
    "that strictly conforms to the provided JSON Schema. "
    "Do NOT wrap the JSON in markdown code fences (no ```json or ```). "
    "Do NOT include any explanations, preamble, or extra text outside the JSON object."
)

FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def build_sample_manifest(base_dir: Path, manifest_path: Path) -> List[Dict[str, Any]]:
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    records: List[Dict[str, Any]] = []

    # 1. Text: 500 rows stratified by (schema_complexity, question_difficulty)
    text_df = pq.read_table(base_dir / "data" / "test-00000-of-00001.parquet").to_pandas()
    strata = text_df.groupby(["schema_complexity", "question_difficulty"], dropna=False)
    total_text = len(text_df)
    target_text = 500
    sampled_parts = []
    counts: List[Tuple[Any, int, float]] = []
    for key, grp in strata:
        exact = len(grp) * target_text / total_text
        floor_n = int(math.floor(exact))
        counts.append((key, floor_n, exact - floor_n))
    remainder = target_text - sum(c[1] for c in counts)
    counts.sort(key=lambda x: x[2], reverse=True)
    alloc = {k: n + (1 if i < remainder else 0) for i, (k, n, _) in enumerate(counts)}

    for key, grp in strata:
        n_take = min(len(grp), alloc[key])
        sampled_parts.append(grp.sample(n=n_take, random_state=SEED))
    text_sample = pd.concat(sampled_parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    for _, row in text_sample.iterrows():
        records.append({
            "modality": "text",
            "record_id": str(row["record_id"]),
            "schema_complexity": str(row["schema_complexity"]),
            "question_difficulty": str(row.get("question_difficulty", "")),
            "context": str(row["context"]),
            "question": str(row["question"]),
            "json_schema": str(row["json_schema"]),
            "validated_output": str(row["validated_output"]),
        })

    # 2. Image: all 209 rows
    image_df = pq.read_table(base_dir / "image" / "train-00000-of-00001.parquet").to_pandas()
    for _, row in image_df.iterrows():
        records.append({
            "modality": "image",
            "record_id": str(row["record_id"]),
            "schema_complexity": str(row["schema_complexity"]),
            "source_category": str(row.get("source_category", "")),
            "context": str(row["context"]),
            "question": str(row["question"]),
            "json_schema": str(row["json_schema"]),
            "validated_output": str(row["validated_output"]),
        })

    # 3. Audio: all 115 rows
    audio_df = pq.read_table(base_dir / "audio" / "train-00000-of-00001.parquet").to_pandas()
    for _, row in audio_df.iterrows():
        records.append({
            "modality": "audio",
            "record_id": str(row["record_id"]),
            "schema_complexity": str(row["schema_complexity"]),
            "context": str(row["context"]),
            "question": str(row["question"]),
            "json_schema": str(row["json_schema"]),
            "validated_output": str(row["validated_output"]),
        })

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    # Save lightweight manifest without duplicating giant context strings if desired,
    # or save full metadata index for reproducibility. Save index + counts.
    index_manifest = [
        {
            "modality": r["modality"],
            "record_id": r["record_id"],
            "schema_complexity": r["schema_complexity"],
            **({"question_difficulty": r["question_difficulty"]} if "question_difficulty" in r else {}),
            **({"source_category": r["source_category"]} if "source_category" in r else {}),
        }
        for r in records
    ]
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(index_manifest, f, indent=2)

    return records


def load_records_from_parquets(base_dir: Path, manifest_path: Path) -> List[Dict[str, Any]]:
    if not manifest_path.exists():
        return build_sample_manifest(base_dir, manifest_path)

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    wanted = {(m["modality"], m["record_id"]) for m in manifest}
    lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for modality, rel in [
        ("text", Path("data") / "test-00000-of-00001.parquet"),
        ("image", Path("image") / "train-00000-of-00001.parquet"),
        ("audio", Path("audio") / "train-00000-of-00001.parquet"),
    ]:
        df = pq.read_table(base_dir / rel).to_pandas()
        for _, row in df.iterrows():
            key = (modality, str(row["record_id"]))
            if key in wanted:
                lookup[key] = {
                    "modality": modality,
                    "record_id": str(row["record_id"]),
                    "schema_complexity": str(row["schema_complexity"]),
                    "context": str(row["context"]),
                    "question": str(row["question"]),
                    "json_schema": str(row["json_schema"]),
                    "validated_output": str(row["validated_output"]),
                }

    return [lookup[(m["modality"], m["record_id"])] for m in manifest]


def strip_fences(raw_text: str) -> str:
    m = FENCE_RE.match(raw_text)
    if m:
        return m.group(1)
    return raw_text.strip()


def normalize_leaf_value(val: Any, case_insensitive: bool = False) -> Any:
    if isinstance(val, str):
        s = unicodedata.normalize("NFC", val.strip())
        return s.lower() if case_insensitive else s
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        # Canonicalize numeric equality: 1 == 1.0
        if isinstance(val, float) and math.isnan(val):
            return "NaN"
        f = float(val)
        return int(f) if f.is_integer() else f
    return val


def flatten_leaves(obj: Any, prefix: str = "") -> Dict[str, Any]:
    leaves: Dict[str, Any] = {}
    if isinstance(obj, dict):
        if not obj:
            leaves[prefix or "$"] = {}
        else:
            for k in sorted(obj.keys()):
                child_prefix = f"{prefix}.{k}" if prefix else str(k)
                leaves.update(flatten_leaves(obj[k], child_prefix))
    elif isinstance(obj, list):
        if not obj:
            leaves[prefix or "$"] = []
        else:
            for idx, item in enumerate(obj):
                child_prefix = f"{prefix}[{idx}]"
                leaves.update(flatten_leaves(item, child_prefix))
    else:
        leaves[prefix or "$"] = obj
    return leaves


def values_equal(a: Any, b: Any, case_insensitive: bool = False) -> bool:
    na = normalize_leaf_value(a, case_insensitive=case_insensitive)
    nb = normalize_leaf_value(b, case_insensitive=case_insensitive)
    if type(na) is bool or type(nb) is bool:
        return type(na) is type(nb) and na == nb
    if isinstance(na, (int, float)) and isinstance(nb, (int, float)):
        return na == nb
    return type(na) is type(nb) and na == nb


def score_prediction(
    raw_text: Optional[str],
    json_schema_str: str,
    validated_output_str: str,
) -> Dict[str, Any]:
    schema = json.loads(json_schema_str)
    gt = json.loads(validated_output_str)
    gt_leaves = flatten_leaves(gt)
    total_leaves = len(gt_leaves)

    result = {
        "strict_parse": False,
        "lenient_parse": False,
        "strict_schema_valid": False,
        "lenient_schema_valid": False,
        "total_leaves": total_leaves,
        "strict_matched_leaves_cs": 0,
        "strict_matched_leaves_ci": 0,
        "strict_exact_match_cs": False,
        "strict_exact_match_ci": False,
    }

    if raw_text is None or not isinstance(raw_text, str):
        return result

    strict_obj = None
    try:
        strict_obj = json.loads(raw_text)
        result["strict_parse"] = True
    except Exception:
        pass

    lenient_obj = None
    if result["strict_parse"]:
        lenient_obj = strict_obj
        result["lenient_parse"] = True
    else:
        try:
            stripped = strip_fences(raw_text)
            lenient_obj = json.loads(stripped)
            result["lenient_parse"] = True
        except Exception:
            pass

    if result["strict_parse"]:
        try:
            jsonschema.validate(instance=strict_obj, schema=schema)
            result["strict_schema_valid"] = True
        except Exception:
            pass

    if result["lenient_parse"]:
        if result["strict_schema_valid"]:
            result["lenient_schema_valid"] = True
        else:
            try:
                jsonschema.validate(instance=lenient_obj, schema=schema)
                result["lenient_schema_valid"] = True
            except Exception:
                pass

    # Primary value accuracy is computed strictly on strictly-parsed predictions
    if result["strict_parse"]:
        pred_leaves = flatten_leaves(strict_obj)
        matched_cs = 0
        matched_ci = 0
        for path, gt_val in gt_leaves.items():
            if path in pred_leaves:
                if values_equal(pred_leaves[path], gt_val, case_insensitive=False):
                    matched_cs += 1
                if values_equal(pred_leaves[path], gt_val, case_insensitive=True):
                    matched_ci += 1
        result["strict_matched_leaves_cs"] = matched_cs
        result["strict_matched_leaves_ci"] = matched_ci
        extra_keys = set(pred_leaves.keys()) - set(gt_leaves.keys())
        result["strict_exact_match_cs"] = (matched_cs == total_leaves) and (len(extra_keys) == 0)
        result["strict_exact_match_ci"] = (matched_ci == total_leaves) and (len(extra_keys) == 0)

    return result


def estimate_cost(model_id: str, usage: Optional[Dict[str, Any]]) -> float:
    if not usage:
        return 0.0
    if "cost" in usage and usage["cost"] is not None:
        try:
            return float(usage["cost"])
        except (TypeError, ValueError):
            pass
    rates = FALLBACK_RATES.get(model_id, {"prompt": 0.0, "completion": 0.0})
    pt = float(usage.get("prompt_tokens") or 0)
    ct = float(usage.get("completion_tokens") or 0)
    return pt * rates["prompt"] + ct * rates["completion"]


class BudgetState:
    def __init__(self, initial_spend: float, cap_usd: float):
        self.spend = initial_spend
        self.cap_usd = cap_usd
        self.aborted = initial_spend >= cap_usd
        self.lock = asyncio.Lock()


async def call_openrouter(
    client: httpx.AsyncClient,
    api_key: str,
    model_id: str,
    record: Dict[str, Any],
) -> Dict[str, Any]:
    user_content = (
        f"Context:\n{record['context']}\n\n"
        f"Question:\n{record['question']}\n\n"
        f"JSON Schema:\n{record['json_schema']}\n\n"
        "Return ONLY the raw JSON object matching the schema."
    )
    base_payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
        "reasoning": {"enabled": False},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    reasoning_rejected = False
    payload = dict(base_payload)
    last_error = None

    for attempt in range(MAX_RETRIES + 1):
        t0 = time.perf_counter()
        try:
            resp = await client.post(OPENROUTER_URL, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if resp.status_code == 400 and "reasoning" in payload and "reasoning" in resp.text.lower():
                reasoning_rejected = True
                payload = {k: v for k, v in base_payload.items() if k != "reasoning"}
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(min(2 ** attempt, 16))
                    continue
                return {
                    "ok": False,
                    "error": last_error,
                    "latency_ms": latency_ms,
                    "reasoning_rejected": reasoning_rejected,
                    "raw_text": None,
                    "usage": None,
                    "cost_usd": 0.0,
                }

            if resp.status_code != 200:
                return {
                    "ok": False,
                    "error": f"HTTP {resp.status_code}: {resp.text[:500]}",
                    "latency_ms": latency_ms,
                    "reasoning_rejected": reasoning_rejected,
                    "raw_text": None,
                    "usage": None,
                    "cost_usd": 0.0,
                }

            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            raw_text = msg.get("content")
            usage = data.get("usage") or {}
            cost_usd = estimate_cost(model_id, usage)

            return {
                "ok": True,
                "error": None,
                "latency_ms": latency_ms,
                "reasoning_rejected": reasoning_rejected,
                "finish_reason": choice.get("finish_reason"),
                "reasoning_content_present": bool(msg.get("reasoning") or msg.get("reasoning_content")),
                "raw_text": raw_text,
                "usage": usage,
                "cost_usd": cost_usd,
            }
        except (httpx.TimeoutException, httpx.TransportError, json.JSONDecodeError) as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < MAX_RETRIES:
                await asyncio.sleep(min(2 ** attempt, 16))
                continue
            return {
                "ok": False,
                "error": last_error,
                "latency_ms": latency_ms,
                "reasoning_rejected": reasoning_rejected,
                "raw_text": None,
                "usage": None,
                "cost_usd": 0.0,
            }

    return {
        "ok": False,
        "error": last_error or "Unknown error",
        "latency_ms": 0.0,
        "reasoning_rejected": reasoning_rejected,
        "raw_text": None,
        "usage": None,
        "cost_usd": 0.0,
    }


def load_existing_jsonl(path: Path) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], float]:
    seen: Dict[Tuple[str, str], Dict[str, Any]] = {}
    spend = 0.0
    if not path.exists():
        return seen, spend
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (row["modality"], row["record_id"])
            seen[key] = row
            spend += float(row.get("cost_usd") or 0.0)
    return seen, spend


async def run_model(
    client: httpx.AsyncClient,
    api_key: str,
    model_id: str,
    records: List[Dict[str, Any]],
    out_dir: Path,
    budget: BudgetState,
) -> None:
    out_path = out_dir / f"{model_slug(model_id)}.jsonl"
    existing, _ = load_existing_jsonl(out_path)
    pending = [r for r in records if (r["modality"], r["record_id"]) not in existing]
    print(f"[{model_id}] total={len(records)}, already_done={len(existing)}, pending={len(pending)}")
    if not pending:
        return

    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    file_lock = asyncio.Lock()
    completed = 0

    with out_path.open("a", encoding="utf-8") as fout:
        async def worker(rec: Dict[str, Any]) -> None:
            nonlocal completed
            async with sem:
                async with budget.lock:
                    if budget.aborted:
                        return

                api_res = await call_openrouter(client, api_key, model_id, rec)
                scores = score_prediction(api_res["raw_text"], rec["json_schema"], rec["validated_output"])

                entry = {
                    "model": model_id,
                    "modality": rec["modality"],
                    "record_id": rec["record_id"],
                    "schema_complexity": rec["schema_complexity"],
                    "ok": api_res["ok"],
                    "error": api_res["error"],
                    "latency_ms": api_res["latency_ms"],
                    "reasoning_rejected": api_res["reasoning_rejected"],
                    "reasoning_content_present": api_res.get("reasoning_content_present", False),
                    "finish_reason": api_res.get("finish_reason"),
                    "usage": api_res["usage"],
                    "cost_usd": api_res["cost_usd"],
                    "raw_text": api_res["raw_text"],
                    "scores": scores,
                }

                async with budget.lock:
                    budget.spend += float(api_res["cost_usd"] or 0.0)
                    if budget.spend >= budget.cap_usd and not budget.aborted:
                        budget.aborted = True
                        print(f"[BUDGET CAP] Reached ${budget.spend:.4f} >= ${budget.cap_usd:.2f}. Aborting remaining requests.")

                async with file_lock:
                    fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed += 1
                    if completed % 100 == 0 or completed == len(pending):
                        print(f"[{model_id}] progress {completed}/{len(pending)} | total_spend=${budget.spend:.4f}")

        tasks = [asyncio.create_task(worker(r)) for r in pending]
        await asyncio.gather(*tasks)


def aggregate_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    ok_rows = [r for r in rows if r.get("ok")]
    strict_parse = sum(1 for r in rows if r["scores"]["strict_parse"])
    lenient_parse = sum(1 for r in rows if r["scores"]["lenient_parse"])
    strict_schema = sum(1 for r in rows if r["scores"]["strict_schema_valid"])
    lenient_schema = sum(1 for r in rows if r["scores"]["lenient_schema_valid"])
    total_leaves = sum(r["scores"]["total_leaves"] for r in rows)
    matched_cs = sum(r["scores"]["strict_matched_leaves_cs"] for r in rows)
    matched_ci = sum(r["scores"]["strict_matched_leaves_ci"] for r in rows)
    em_cs = sum(1 for r in rows if r["scores"]["strict_exact_match_cs"])
    em_ci = sum(1 for r in rows if r["scores"]["strict_exact_match_ci"])
    latencies = [r["latency_ms"] for r in ok_rows if r.get("latency_ms") is not None]
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
    reasoning_tokens = sum(
        int(((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        for r in rows
    )
    reasoning_content_hits = sum(1 for r in rows if r.get("reasoning_content_present"))

    return {
        "n": n,
        "api_ok": len(ok_rows),
        "strict_parse_rate": strict_parse / n,
        "lenient_parse_rate": lenient_parse / n,
        "strict_schema_rate": strict_schema / n,
        "lenient_schema_rate": lenient_schema / n,
        "leaf_acc_cs": (matched_cs / total_leaves) if total_leaves else 0.0,
        "leaf_acc_ci": (matched_ci / total_leaves) if total_leaves else 0.0,
        "exact_match_cs": em_cs / n,
        "exact_match_ci": em_ci / n,
        "total_leaves": total_leaves,
        "median_latency_ms": statistics.median(latencies) if latencies else 0.0,
        "total_cost_usd": total_cost,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_content_hits": reasoning_content_hits,
    }


def compute_and_save_summary(out_dir: Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"models": {}}
    md_lines: List[str] = [
        "# SOB OpenRouter Baseline Benchmark Summary",
        "",
        "Settings: unconstrained generation (no `response_format`), `temperature=0.0`, `reasoning: {enabled: false}`, primary scoring = strict raw `json.loads` + minimal canonicalization (trimmed + NFC + numeric equivalence, case-sensitive).",
        "",
        "## Overall Results",
        "",
        "| Model | N | API OK | Strict JSON | Fence-Stripped JSON | Strict Schema | Leaf Acc (CS) | Leaf Acc (CI) | Full Exact Match (CS) | Median Latency (ms) | Spend (USD) | Reasoning Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for model_id in MODELS:
        path = out_dir / f"{model_slug(model_id)}.jsonl"
        rows_map, _ = load_existing_jsonl(path)
        rows = list(rows_map.values())
        if not rows:
            continue

        overall = aggregate_rows(rows)
        by_modality = {}
        for mod in ["text", "image", "audio"]:
            sub = [r for r in rows if r["modality"] == mod]
            if sub:
                by_modality[mod] = aggregate_rows(sub)

        by_complexity = {}
        for comp in ["medium", "hard"]:
            sub = [r for r in rows if r["schema_complexity"] == comp]
            if sub:
                by_complexity[comp] = aggregate_rows(sub)

        summary["models"][model_id] = {
            "overall": overall,
            "by_modality": by_modality,
            "by_complexity": by_complexity,
        }

        md_lines.append(
            f"| `{model_id}` | {overall['n']} | {overall['api_ok']} | "
            f"{overall['strict_parse_rate']:.1%} | {overall['lenient_parse_rate']:.1%} | "
            f"{overall['strict_schema_rate']:.1%} | {overall['leaf_acc_cs']:.1%} | "
            f"{overall['leaf_acc_ci']:.1%} | {overall['exact_match_cs']:.1%} | "
            f"{overall['median_latency_ms']:.0f} | ${overall['total_cost_usd']:.4f} | "
            f"{overall['reasoning_tokens']} |"
        )

    md_lines.extend(["", "## Breakdown by Modality", ""])
    md_lines.append("| Model | Modality | N | Strict JSON | Strict Schema | Leaf Acc (CS) | Exact Match (CS) |")
    md_lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for model_id, mdata in summary["models"].items():
        for mod, stats in mdata["by_modality"].items():
            md_lines.append(
                f"| `{model_id}` | {mod} | {stats['n']} | {stats['strict_parse_rate']:.1%} | "
                f"{stats['strict_schema_rate']:.1%} | {stats['leaf_acc_cs']:.1%} | {stats['exact_match_cs']:.1%} |"
            )

    md_lines.extend(["", "## Breakdown by Schema Complexity", ""])
    md_lines.append("| Model | Complexity | N | Strict JSON | Strict Schema | Leaf Acc (CS) | Exact Match (CS) |")
    md_lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for model_id, mdata in summary["models"].items():
        for comp, stats in mdata["by_complexity"].items():
            md_lines.append(
                f"| `{model_id}` | {comp} | {stats['n']} | {stats['strict_parse_rate']:.1%} | "
                f"{stats['strict_schema_rate']:.1%} | {stats['leaf_acc_cs']:.1%} | {stats['exact_match_cs']:.1%} |"
            )

    total_spend = sum(m["overall"]["total_cost_usd"] for m in summary["models"].values())
    summary["total_spend_usd"] = total_spend
    md_lines.extend(["", f"**Total Spend:** ${total_spend:.4f}", ""])

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (out_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return summary


async def async_main(args: argparse.Namespace) -> None:
    base_dir = Path(__file__).resolve().parent
    main_out_dir = base_dir / "benchmark_results"
    main_out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = main_out_dir / "sample_manifest.json"

    out_dir = (main_out_dir / "smoke") if args.smoke else main_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.score_only:
        summary = compute_and_save_summary(out_dir)
        print(f"Recomputed summary in {out_dir}. Total spend: ${summary['total_spend_usd']:.4f}")
        return

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")

    records = load_records_from_parquets(base_dir, manifest_path)
    if args.smoke:
        # 2 records from text (or 1 text + 1 image)
        records = [r for r in records if r["modality"] == "text"][:1] + [r for r in records if r["modality"] == "image"][:1]

    # Sum initial spend from existing jsonl files in out_dir
    initial_spend = 0.0
    for model_id in MODELS:
        _, s = load_existing_jsonl(out_dir / f"{model_slug(model_id)}.jsonl")
        initial_spend += s

    budget = BudgetState(initial_spend=initial_spend, cap_usd=BUDGET_CAP_USD)
    print(f"Loaded {len(records)} records. Initial spend=${initial_spend:.4f}, cap=${BUDGET_CAP_USD:.2f}")

    limits = httpx.Limits(max_connections=MAX_CONCURRENCY + 4, max_keepalive_connections=MAX_CONCURRENCY)
    async with httpx.AsyncClient(limits=limits) as client:
        for model_id in MODELS:
            if budget.aborted:
                print(f"[BUDGET CAP] Skipping {model_id} because spend=${budget.spend:.4f} >= ${budget.cap_usd:.2f}")
                break
            await run_model(client, api_key, model_id, records, out_dir, budget)

    summary = compute_and_save_summary(out_dir)
    print(f"Done. Summary saved to {out_dir / 'summary.md'} | Total spend: ${summary['total_spend_usd']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenRouter SOB baseline benchmark")
    parser.add_argument("--smoke", action="store_true", help="Run 2-record smoke test per model into benchmark_results/smoke/")
    parser.add_argument("--score-only", action="store_true", help="Recompute summary.json and summary.md from existing JSONL files")
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
