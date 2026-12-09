import json
import math
import re
import statistics
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jsonschema
import pandas as pd
import pyarrow.parquet as pq

SEED = 42
FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", flags=re.DOTALL)


def largest_remainder_alloc(groups: List[Tuple[Any, pd.DataFrame]], target_n: int) -> Dict[Any, int]:
    total_n = sum(len(g) for _, g in groups)
    allocs = []
    for key, grp in groups:
        exact = target_n * (len(grp) / total_n)
        floor_n = int(math.floor(exact))
        allocs.append([key, len(grp), floor_n, exact - floor_n])
    remaining = target_n - sum(a[2] for a in allocs)
    order = sorted(range(len(allocs)), key=lambda i: (-allocs[i][3], str(allocs[i][0])))
    for idx in order[:remaining]:
        allocs[idx][2] += 1
    return {a[0]: min(a[1], a[2]) for a in allocs}


def stratified_sample_df(df: pd.DataFrame, group_cols: List[str], target_n: int, seed: int = SEED) -> pd.DataFrame:
    groups = list(df.groupby(group_cols, sort=True, dropna=False))
    alloc = largest_remainder_alloc(groups, target_n)
    parts = [grp.sample(n=alloc[key], random_state=seed) for key, grp in groups if alloc[key] > 0]
    sampled = pd.concat(parts, ignore_index=False).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert len(sampled) == target_n, f"Expected {target_n}, got {len(sampled)}"
    return sampled


def row_to_record(row: pd.Series, modality: str, has_qdiff: bool = False) -> Dict[str, Any]:
    return {
        "record_id": str(row["record_id"]),
        "modality": modality,
        "schema_complexity": str(row["schema_complexity"]),
        "question_difficulty": str(row["question_difficulty"]) if has_qdiff and pd.notna(row["question_difficulty"]) else None,
        "context": str(row["context"]),
        "question": str(row["question"]),
        "json_schema": str(row["json_schema"]),
        "validated_output": str(row["validated_output"]),
    }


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


def score_prediction(raw_text: Optional[str], json_schema_str: str, validated_output_str: str) -> Dict[str, Any]:
    schema = json.loads(json_schema_str)
    gt_obj = json.loads(validated_output_str)
    gt_leaves = flatten_leaves(gt_obj)
    gt_leaf_count = len(gt_leaves)

    strict_parse_ok = False
    strict_obj = None
    if isinstance(raw_text, str):
        try:
            strict_obj = json.loads(raw_text)
            strict_parse_ok = True
        except Exception:
            pass

    lenient_parse_ok = strict_parse_ok
    lenient_obj = strict_obj
    if not strict_parse_ok and isinstance(raw_text, str):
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
    }


def aggregate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    total_gt = sum(r["gt_leaf_count"] for r in rows)
    m_cs = sum(r["matched_leaves_cs"] for r in rows)
    m_ci = sum(r["matched_leaves_ci"] for r in rows)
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
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    sft_dir = base_dir / "sft_data"
    sft_dir.mkdir(parents=True, exist_ok=True)

    # Load all parquets
    text_train_df = pq.read_table(base_dir / "data" / "train-00000-of-00001.parquet").to_pandas()
    text_val_df = pq.read_table(base_dir / "data" / "validation-00000-of-00001.parquet").to_pandas()
    text_test_df = pq.read_table(base_dir / "data" / "test-00000-of-00001.parquet").to_pandas()
    image_df = pq.read_table(base_dir / "image" / "train-00000-of-00001.parquet").to_pandas()
    audio_df = pq.read_table(base_dir / "audio" / "train-00000-of-00001.parquet").to_pandas()

    # 1. Build test_663_manifest.json
    with (base_dir / "benchmark_results" / "sample_manifest.json").open("r", encoding="utf-8") as f:
        orig_manifest = json.load(f)
    orig_items = orig_manifest["records"] if isinstance(orig_manifest, dict) and "records" in orig_manifest else orig_manifest
    text_test_ids = [str(it["record_id"]) for it in orig_items if it["modality"] == "text"]
    assert len(text_test_ids) == 500
    text_test_lookup = {str(r["record_id"]): r for _, r in text_test_df.iterrows()}
    text_test_records = [row_to_record(text_test_lookup[rid], "text", has_qdiff=True) for rid in text_test_ids]

    # Image: 105 test stratified by source_category
    image_test_df = stratified_sample_df(image_df, ["source_category"], target_n=105, seed=SEED)
    image_test_ids = set(image_test_df["record_id"].astype(str))
    image_train_df = image_df[~image_df["record_id"].astype(str).isin(image_test_ids)].reset_index(drop=True)
    assert len(image_test_df) == 105 and len(image_train_df) == 104

    # Audio: 58 test stratified by 4 context-length quartiles
    audio_df_q = audio_df.copy()
    audio_df_q["_ctx_q"] = pd.qcut(audio_df_q["context"].astype(str).str.len(), q=4, labels=False)
    audio_test_df = stratified_sample_df(audio_df_q, ["_ctx_q"], target_n=58, seed=SEED)
    audio_test_ids = set(audio_test_df["record_id"].astype(str))
    audio_train_df = audio_df[~audio_df["record_id"].astype(str).isin(audio_test_ids)].reset_index(drop=True)
    assert len(audio_test_df) == 58 and len(audio_train_df) == 57

    image_test_records = [row_to_record(r, "image") for _, r in image_test_df.iterrows()]
    audio_test_records = [row_to_record(r, "audio") for _, r in audio_test_df.iterrows()]
    test_663_records = text_test_records + image_test_records + audio_test_records
    assert len(test_663_records) == 663

    test_manifest = {
        "seed": SEED,
        "total_records": len(test_663_records),
        "counts_by_modality": {"text": 500, "image": 105, "audio": 58},
        "records": [
            {
                "record_id": r["record_id"],
                "modality": r["modality"],
                "schema_complexity": r["schema_complexity"],
                "question_difficulty": r["question_difficulty"],
            }
            for r in test_663_records
        ],
    }
    (sft_dir / "test_663_manifest.json").write_text(json.dumps(test_manifest, indent=2), encoding="utf-8")

    # 2. Build train_mix.jsonl (5000 text [70% hard / 30% medium] + 6x image_train [624] + 6x audio_train [342] = 5966)
    # Upstream SOB has 140 duplicate record_ids shared between data/train and data/validation;
    # deduplicate and exclude any validation/test record_ids so train/val/test are 100% disjoint.
    text_val_df = text_val_df.drop_duplicates(subset=["record_id"]).reset_index(drop=True)
    val_and_test_text_ids = set(text_val_df["record_id"].astype(str)) | set(text_test_ids)
    clean_text_train_df = (
        text_train_df.drop_duplicates(subset=["record_id"])
        .loc[lambda d: ~d["record_id"].astype(str).isin(val_and_test_text_ids)]
        .reset_index(drop=True)
    )
    hard_text_df = clean_text_train_df[clean_text_train_df["schema_complexity"] == "hard"]
    med_text_df = clean_text_train_df[clean_text_train_df["schema_complexity"] == "medium"]
    hard_sample = stratified_sample_df(hard_text_df, ["question_difficulty"], target_n=3500, seed=SEED)
    med_sample = stratified_sample_df(med_text_df, ["question_difficulty"], target_n=1500, seed=SEED)
    text_train_sample = pd.concat([hard_sample, med_sample], ignore_index=True)

    train_records: List[Dict[str, Any]] = []
    for _, r in text_train_sample.iterrows():
        train_records.append(row_to_record(r, "text", has_qdiff=True))
    for _ in range(6):
        for _, r in image_train_df.iterrows():
            train_records.append(row_to_record(r, "image"))
    for _ in range(6):
        for _, r in audio_train_df.iterrows():
            train_records.append(row_to_record(r, "audio"))

    # Deterministic shuffle
    train_records = pd.DataFrame(train_records).sample(frac=1.0, random_state=SEED).to_dict(orient="records")
    assert len(train_records) == 5966, f"Expected 5966 train rows, got {len(train_records)}"

    with (sft_dir / "train_mix.jsonl").open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Build val_500.jsonl (500 rows stratified from data/validation)
    val_sample_df = stratified_sample_df(text_val_df, ["schema_complexity", "question_difficulty"], target_n=500, seed=SEED)
    val_records = [row_to_record(r, "text", has_qdiff=True) for _, r in val_sample_df.iterrows()]
    with (sft_dir / "val_500.jsonl").open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Assert zero overlap across train / val / test
    train_keys = {(r["modality"], r["record_id"]) for r in train_records}
    val_keys = {(r["modality"], r["record_id"]) for r in val_records}
    test_keys = {(r["modality"], r["record_id"]) for r in test_663_records}
    assert len(train_keys & val_keys) == 0, "Overlap between train and val!"
    assert len(train_keys & test_keys) == 0, "Overlap between train and test!"
    assert len(val_keys & test_keys) == 0, "Overlap between val and test!"
    print(f"Splits verified (ZERO overlap): train={len(train_records)} (unique={len(train_keys)}), val={len(val_records)}, test={len(test_663_records)}")

    # 4. Re-score all existing saved baseline JSONLs on exact 663 test records
    test_lookup = {(r["modality"], r["record_id"]): r for r in test_663_records}
    baseline_files = [
        ("qwen/qwen3.5-9b (OpenRouter)", base_dir / "benchmark_results" / "qwen__qwen3.5-9b.jsonl"),
        ("qwen/qwen3-vl-8b-instruct (OpenRouter)", base_dir / "benchmark_results" / "qwen__qwen3-vl-8b-instruct.jsonl"),
        ("nvidia/nemotron-3-nano-30b-a3b (OpenRouter)", base_dir / "benchmark_results" / "nvidia__nemotron-3-nano-30b-a3b.jsonl"),
        ("mistralai/ministral-8b-2512 (OpenRouter)", base_dir / "benchmark_results" / "mistralai__ministral-8b-2512.jsonl"),
        ("RikiyaT/Qwen3.5-0.8B-weight-space-programming (L4)", base_dir / "benchmark_results" / "unlooped" / "RikiyaT__Qwen3.5-0.8B-weight-space-programming.jsonl"),
        ("occ-ai/Qwen3.5-0.8B-Unloop (L4)", base_dir / "benchmark_results" / "unlooped" / "occ-ai__Qwen3.5-0.8B-Unloop.jsonl"),
    ]

    baselines: Dict[str, Any] = {}
    for label, path in baseline_files:
        if not path.exists():
            continue
        scored = []
        seen = set()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                key = (obj["modality"], str(obj["record_id"]))
                if key in test_lookup and key not in seen:
                    seen.add(key)
                    src = test_lookup[key]
                    raw = obj.get("raw_output") if "raw_output" in obj else obj.get("raw_text")
                    sc = score_prediction(raw, src["json_schema"], src["validated_output"])
                    sc["modality"] = src["modality"]
                    sc["schema_complexity"] = src["schema_complexity"]
                    sc["question_difficulty"] = src["question_difficulty"]
                    scored.append(sc)
        assert len(scored) == 663, f"{label} had {len(scored)} matching rows, expected 663"
        baselines[label] = {
            "overall": aggregate_metrics(scored),
            "by_modality": {m: aggregate_metrics([x for x in scored if x["modality"] == m]) for m in ["text", "image", "audio"]},
            "by_schema_complexity": {c: aggregate_metrics([x for x in scored if x["schema_complexity"] == c]) for c in ["medium", "hard"]},
        }

    (sft_dir / "baselines_663.json").write_text(json.dumps(baselines, indent=2), encoding="utf-8")

    pct = lambda x: f"{x * 100:.2f}%"
    md = [
        "# Saved Baselines Re-Scored on Exact Held-Out 663-Record Test Split",
        "",
        "Split: 500 `text` + 105 `image` + 58 `audio` = 663 unseen records (`seed=42`).",
        "",
        "## Overall (N = 663)",
        "",
        "| Model | Strict Parse | Lenient Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, d in baselines.items():
        m = d["overall"]
        md.append(f"| `{label}` | {pct(m['strict_parse_rate'])} | {pct(m['lenient_parse_rate'])} | {pct(m['strict_schema_rate'])} | {pct(m['leaf_acc_cs'])} | {pct(m['exact_match_cs'])} | {pct(m['leaf_acc_ci'])} |")

    md.extend(["", "## By Modality (Leaf Acc CS / Strict Schema)", "", "| Model | Text (500) | Image (105) | Audio (58) |", "|---|---:|---:|---:|"])
    for label, d in baselines.items():
        t = d["by_modality"]["text"]
        i = d["by_modality"]["image"]
        a = d["by_modality"]["audio"]
        md.append(f"| `{label}` | {pct(t['leaf_acc_cs'])} ({pct(t['strict_schema_rate'])}) | {pct(i['leaf_acc_cs'])} ({pct(i['strict_schema_rate'])}) | {pct(a['leaf_acc_cs'])} ({pct(a['strict_schema_rate'])}) |")

    (sft_dir / "baselines_663.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved 663-record baselines to {sft_dir / 'baselines_663.md'}")


if __name__ == "__main__":
    main()
