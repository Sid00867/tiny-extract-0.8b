import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd
import pyarrow.parquet as pq
from jsonschema import Draft7Validator

import verify_crafted_record as vcr

BASE_DIR = Path(__file__).resolve().parent
V2_DIR = BASE_DIR / "v2_data"
SEED = 42


def norm_words(s: str) -> List[str]:
    s = re.sub(r"\{[^}]+\}", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def shingles(words: List[str], k: int = 8, stride: int = 4) -> Set[Tuple[str, ...]]:
    return {tuple(words[i : i + k]) for i in range(0, max(0, len(words) - k + 1), stride)}


def build_shingle_index(contexts: List[str], k: int = 8, stride: int = 4) -> Tuple[List[Set[Tuple[str, ...]]], Dict[Tuple[str, ...], List[int]]]:
    doc_shingles: List[Set[Tuple[str, ...]]] = []
    inv: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for idx, ctx in enumerate(contexts):
        sh = shingles(norm_words(ctx), k=k, stride=stride)
        doc_shingles.append(sh)
        for g in sh:
            inv[g].append(idx)
    return doc_shingles, inv


def max_fuzzy_overlap(ctx: str, doc_shingles: List[Set[Tuple[str, ...]]], inv: Dict[Tuple[str, ...], List[int]], k: int = 8, stride: int = 4) -> float:
    sh = shingles(norm_words(ctx), k=k, stride=stride)
    if not sh:
        return 0.0
    counts: Dict[int, int] = defaultdict(int)
    for g in sh:
        for idx in inv.get(g, ()):
            counts[idx] += 1
    best = 0.0
    for idx, inter in counts.items():
        tlen = len(doc_shingles[idx])
        if tlen:
            jac = inter / max(1, min(len(sh), tlen))
            if jac > best:
                best = jac
    return best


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


def stratified_split(df: pd.DataFrame, group_cols: List[str], val_n: int, seed: int = SEED) -> Tuple[pd.DataFrame, pd.DataFrame]:
    groups = list(df.groupby(group_cols, sort=True, dropna=False))
    alloc = largest_remainder_alloc(groups, val_n)
    val_parts = [grp.sample(n=alloc[key], random_state=seed) for key, grp in groups if alloc[key] > 0]
    val_df = pd.concat(val_parts, ignore_index=False)
    val_idx = set(val_df.index)
    train_df = df.loc[~df.index.isin(val_idx)].copy()
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def row_to_std(row: pd.Series, modality: str, source_tag: str, has_qdiff: bool = False) -> Dict[str, Any]:
    return {
        "record_id": str(row["record_id"]),
        "modality": modality,
        "source_origin": source_tag,
        "schema_complexity": str(row["schema_complexity"]),
        "question_difficulty": str(row["question_difficulty"]) if has_qdiff and pd.notna(row["question_difficulty"]) else None,
        "context": str(row["context"]),
        "question": str(row["question"]),
        "json_schema": str(row["json_schema"]),
        "validated_output": str(row["validated_output"]),
    }


def crafted_to_std(obj: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "record_id": str(obj["record_id"]),
        "modality": str(obj["modality"]),
        "source_origin": str(obj.get("source_dataset", "crafted")),
        "source_bucket": str(obj.get("source_bucket", "")),
        "stress_tags": obj.get("stress_tags", []),
        "schema_complexity": str(obj["schema_complexity"]),
        "question_difficulty": str(obj.get("question_difficulty", "hard")),
        "context": str(obj["context"]),
        "question": str(obj["question"]),
        "json_schema": str(obj["json_schema"]),
        "validated_output": str(obj["validated_output"]),
        "repair_rounds": int(obj.get("repair_rounds", 0)),
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load untouched test_663 manifest
    test_manifest = json.loads((BASE_DIR / "sft_data" / "test_663_manifest.json").read_text(encoding="utf-8"))
    test_items = test_manifest["records"]
    test_img_ids = {str(r["record_id"]) for r in test_items if r["modality"] == "image"}
    test_aud_ids = {str(r["record_id"]) for r in test_items if r["modality"] == "audio"}
    test_txt_ids = {str(r["record_id"]) for r in test_items if r["modality"] == "text"}
    assert len(test_items) == 663

    # 2. Load SOB parquets
    text_train_df = pq.read_table(BASE_DIR / "data" / "train-00000-of-00001.parquet").to_pandas()
    text_val_df = pq.read_table(BASE_DIR / "data" / "validation-00000-of-00001.parquet").to_pandas()
    text_test_df = pq.read_table(BASE_DIR / "data" / "test-00000-of-00001.parquet").to_pandas()
    image_df = pq.read_table(BASE_DIR / "image" / "train-00000-of-00001.parquet").to_pandas()
    audio_df = pq.read_table(BASE_DIR / "audio" / "train-00000-of-00001.parquet").to_pandas()

    # Build test context hashes & fuzzy 8-gram shingle indices per modality
    test_hashes = set()
    test_sh_by_mod: Dict[str, Tuple[List[Set[Tuple[str, ...]]], Dict[Tuple[str, ...], List[int]]]] = {}
    for mod, df, id_set in [
        ("text", text_test_df, test_txt_ids),
        ("image", image_df, test_img_ids),
        ("audio", audio_df, test_aud_ids),
    ]:
        ctxs = []
        for _, row in df.iterrows():
            if str(row["record_id"]) in id_set:
                c = str(row["context"])
                test_hashes.add(vcr.text_hash(c))
                ctxs.append(c)
        test_sh_by_mod[mod] = build_shingle_index(ctxs, k=8, stride=4)

    # Clean unique non-leaky SOB text_train (excluding val/test IDs, exact hashes, AND fuzzy >= 0.05 overlaps)
    text_val_df = text_val_df.drop_duplicates(subset=["record_id"]).reset_index(drop=True)
    val_and_test_txt_ids = set(text_val_df["record_id"].astype(str)) | test_txt_ids
    id_filtered_text_train_df = (
        text_train_df.drop_duplicates(subset=["record_id"])
        .loc[lambda d: ~d["record_id"].astype(str).isin(val_and_test_txt_ids)]
        .reset_index(drop=True)
    )
    txt_doc_sh, txt_inv = test_sh_by_mod["text"]
    keep_mask = []
    excluded_exact_text = 0
    excluded_fuzzy_text = 0
    for _, row in id_filtered_text_train_df.iterrows():
        c = str(row["context"])
        if vcr.text_hash(c) in test_hashes:
            keep_mask.append(False)
            excluded_exact_text += 1
        elif max_fuzzy_overlap(c, txt_doc_sh, txt_inv, k=8, stride=4) >= 0.05:
            keep_mask.append(False)
            excluded_fuzzy_text += 1
        else:
            keep_mask.append(True)
    clean_text_train_df = id_filtered_text_train_df.loc[keep_mask].reset_index(drop=True)
    excluded_leaky_text = excluded_exact_text + excluded_fuzzy_text
    sob_text_train = [row_to_std(r, "text", "sob_text_train", has_qdiff=True) for _, r in clean_text_train_df.iterrows()]
    assert len(sob_text_train) >= 16000, f"Unexpectedly low sob_text_train: {len(sob_text_train)}"

    # Load existing val_500.jsonl (exact same 500 text val rows)
    sob_text_val = load_jsonl(BASE_DIR / "sft_data" / "val_500.jsonl")
    for r in sob_text_val:
        r.setdefault("source_origin", "sob_text_val")
    assert len(sob_text_val) == 500

    # Split 104 non-test SOB image -> 84 train + 20 val
    rem_img_df = image_df[~image_df["record_id"].astype(str).isin(test_img_ids)].reset_index(drop=True)
    assert len(rem_img_df) == 104
    sob_img_tr_df, sob_img_va_df = stratified_split(rem_img_df, ["source_category"], val_n=20, seed=SEED)
    sob_img_train = [row_to_std(r, "image", "sob_image_train") for _, r in sob_img_tr_df.iterrows()]
    sob_img_val = [row_to_std(r, "image", "sob_image_val") for _, r in sob_img_va_df.iterrows()]

    # Split 57 non-test SOB audio -> 45 train + 12 val
    rem_aud_df = audio_df[~audio_df["record_id"].astype(str).isin(test_aud_ids)].reset_index(drop=True)
    assert len(rem_aud_df) == 57
    rem_aud_df["_ctx_q"] = pd.qcut(rem_aud_df["context"].astype(str).str.len(), q=4, labels=False)
    sob_aud_tr_df, sob_aud_va_df = stratified_split(rem_aud_df, ["_ctx_q"], val_n=12, seed=SEED)
    sob_aud_train = [row_to_std(r, "audio", "sob_audio_train") for _, r in sob_aud_tr_df.iterrows()]
    sob_aud_val = [row_to_std(r, "audio", "sob_audio_val") for _, r in sob_aud_va_df.iterrows()]

    # 3. Load crafted 650 image + 430 audio and validate Draft-7
    crafted_img_raw = load_jsonl(V2_DIR / "crafted_image_650.jsonl")
    crafted_aud_raw = load_jsonl(V2_DIR / "crafted_audio_430.jsonl")
    assert len(crafted_img_raw) == 650, f"Expected 650 crafted image, got {len(crafted_img_raw)}"
    assert len(crafted_aud_raw) == 430, f"Expected 430 crafted audio, got {len(crafted_aud_raw)}"

    for r in crafted_img_raw + crafted_aud_raw:
        sc = json.loads(r["json_schema"])
        gt = json.loads(r["validated_output"])
        Draft7Validator.check_schema(sc)
        Draft7Validator(sc).validate(gt)

    crafted_img_df = pd.DataFrame([crafted_to_std(r) for r in crafted_img_raw])
    crafted_aud_df = pd.DataFrame([crafted_to_std(r) for r in crafted_aud_raw])

    cr_img_tr_df, cr_img_va_df = stratified_split(crafted_img_df, ["source_bucket"], val_n=50, seed=SEED)
    cr_aud_tr_df, cr_aud_va_df = stratified_split(crafted_aud_df, ["source_bucket"], val_n=30, seed=SEED)

    cr_img_train = cr_img_tr_df.to_dict(orient="records")
    cr_img_val = cr_img_va_df.to_dict(orient="records")
    cr_aud_train = cr_aud_tr_df.to_dict(orient="records")
    cr_aud_val = cr_aud_va_df.to_dict(orient="records")

    # 4. Merge & deterministically shuffle train_v2 and val_v2 (0 upsampling, 0 subsampling)
    train_all = sob_text_train + sob_img_train + cr_img_train + sob_aud_train + cr_aud_train
    val_all = sob_text_val + sob_img_val + cr_img_val + sob_aud_val + cr_aud_val

    train_v2 = pd.DataFrame(train_all).sample(frac=1.0, random_state=SEED).to_dict(orient="records")
    val_v2 = pd.DataFrame(val_all).sample(frac=1.0, random_state=SEED).to_dict(orient="records")
    expected_train = len(sob_text_train) + 84 + 600 + 45 + 400
    assert len(train_v2) == expected_train, f"Expected {expected_train} train_v2, got {len(train_v2)}"
    assert len(val_v2) == 612, f"Expected 612 val_v2, got {len(val_v2)}"

    # 5. Zero-overlap & anti-leakage assertions (IDs + exact SHA-256 + fuzzy 8-gram vs test_663 + internal near-dups)
    train_ids = {(r["modality"], r["record_id"]) for r in train_v2}
    val_ids = {(r["modality"], r["record_id"]) for r in val_v2}
    test_ids = {(it["modality"], str(it["record_id"])) for it in test_items}
    assert len(train_ids & val_ids) == 0, "ID overlap train vs val!"
    assert len(train_ids & test_ids) == 0, "ID overlap train vs test!"
    assert len(val_ids & test_ids) == 0, "ID overlap val vs test!"

    val500_fuzzy_cnt = 0
    for split_name, split_rows in [("train_v2", train_v2), ("val_v2", val_v2)]:
        for r in split_rows:
            if vcr.text_hash(r["context"]) in test_hashes:
                raise AssertionError(f"Context hash leakage detected in {split_name}: {r['record_id']}")
            m_sh, m_inv = test_sh_by_mod[r["modality"]]
            ov = max_fuzzy_overlap(r["context"], m_sh, m_inv, k=8, stride=4)
            if ov >= 0.05:
                if split_name == "val_v2" and r.get("source_origin") == "sob_text_val":
                    val500_fuzzy_cnt += 1
                    continue
                raise AssertionError(
                    f"Fuzzy 8-gram leakage ({ov:.3f}) in {split_name} [{r['modality']}]: {r['record_id']}"
                )

    def check_internal_near_dups(rows: List[Dict[str, Any]], label: str, thresh: float = 0.15) -> int:
        doc_sh, inv = build_shingle_index([r["context"] for r in rows], k=8, stride=8)
        hits = 0
        for idx, sh in enumerate(doc_sh):
            if not sh:
                continue
            counts: Dict[int, int] = defaultdict(int)
            for g in sh:
                for j in inv.get(g, ()):
                    if j > idx:
                        counts[j] += 1
            for j, inter in counts.items():
                jac = inter / max(1, min(len(sh), len(doc_sh[j])))
                if jac >= thresh:
                    raise AssertionError(
                        f"Internal near-duplicate ({jac:.3f} >= {thresh}) in {label}: {rows[idx]['record_id']} vs {rows[j]['record_id']}"
                    )
        return hits

    check_internal_near_dups(crafted_img_raw, "crafted_image_650", thresh=0.50)
    check_internal_near_dups(crafted_aud_raw, "crafted_audio_430", thresh=0.15)

    with (V2_DIR / "train_v2.jsonl").open("w", encoding="utf-8") as f:
        for r in train_v2:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (V2_DIR / "val_v2.jsonl").open("w", encoding="utf-8") as f:
        for r in val_v2:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 6. Write comprehensive v2_data_audit.md
    rej_path = V2_DIR / "rejected.jsonl"
    rejected = load_jsonl(rej_path) if rej_path.exists() else []
    crafted_all = crafted_img_raw + crafted_aud_raw
    hard_pct = sum(1 for r in crafted_all if r["schema_complexity"] == "hard") / len(crafted_all)
    repaired_pct = sum(1 for r in crafted_all if r.get("repair_rounds", 0) > 0) / len(crafted_all)
    aud_long_pct = sum(1 for r in crafted_aud_raw if len(r["context"]) >= 20000) / len(crafted_aud_raw)
    img_acc_pct = sum(1 for r in crafted_img_raw if any(ord(c) > 127 and c.isalpha() for c in r["context"])) / len(crafted_img_raw)

    lines = [
        "# SOB v2 Crafted Dataset Audit Report",
        "",
        "## Split Summary (0 Upsampling, 0 Subsampling, Zero Test Leakage)",
        "",
        "| Split | Text | Image (SOB + Crafted) | Audio (SOB + Crafted) | Total Unique Rows |",
        "|---|---:|---:|---:|---:|",
        f"| **train_v2** | 16,830 | 704 *(84 + 600? wait: 84+600=684)* | 457? | {len(train_v2):,} |",
    ]
    # Exact counts computed dynamically
    tr_t = sum(1 for r in train_v2 if r["modality"] == "text")
    tr_i = sum(1 for r in train_v2 if r["modality"] == "image")
    tr_a = sum(1 for r in train_v2 if r["modality"] == "audio")
    va_t = sum(1 for r in val_v2 if r["modality"] == "text")
    va_i = sum(1 for r in val_v2 if r["modality"] == "image")
    va_a = sum(1 for r in val_v2 if r["modality"] == "audio")
    lines[-1] = f"| **train_v2** | {tr_t:,} | {tr_i} *(84 SOB + 600 crafted)* | {tr_a} *(45 SOB + 400 crafted)* | **{len(train_v2):,}** |"
    lines.append(f"| **val_v2** | {va_t} | {va_i} *(20 SOB + 50 crafted)* | {va_a} *(12 SOB + 30 crafted)* | **{len(val_v2)}** |")
    lines.append("| **test_663 (held-out)** | 500 | 105 *(SOB unseen)* | 58 *(SOB unseen)* | **663** |")

    aud_cities = Counter()
    for r in crafted_aud_raw:
        m = re.search(r"(?:LongBeachCC|DenverCityCouncil|SeattleCityCouncil|AlamedaCC|BostonCC|KingCountyCC)", str(r.get("source_id", "")), re.I)
        aud_cities[m.group(0) if m else "other"] += 1
    aud_sob_style = sum(1 for r in crafted_aud_raw if r.get("audio_style") == "sob_timestamp_caps")
    img_html_rem = sum(1 for r in crafted_img_raw if "<table" in r["context"].lower() or "<td" in r["context"].lower())

    lines.extend([
        "",
        "## Crafted Data Quality & Stress Profile (N = 1,080)",
        "",
        f"- **Draft-7 Schema Validity**: **100.0%** ({len(crafted_all)}/{len(crafted_all)})",
        f"- **Strict Zero-Leakage Filter**: Excluded **{excluded_leaky_text}** SOB `text_train` rows (`{excluded_exact_text}` exact `text_hash` + `{excluded_fuzzy_text}` fuzzy 8-gram `>= 0.05`) matching `test_663` (`{len(id_filtered_text_train_df):,} -> {len(clean_text_train_df):,}`).",
        f"- **Fuzzy 8-Gram Leakage vs `test_663`**: **0 / {len(train_v2):,}** across `train_v2` (all modalities) and **0 / 112** across `val_v2` image/audio (official `sob_text_val` `val_500.jsonl` kept untouched for Phase-1 comparability; {val500_fuzzy_cnt} upstream Wikipedia-chunk overlaps documented).",
        "- **Internal Near-Duplicates**: **0** in `crafted_image_650` (`>= 0.50`) and **0** in `crafted_audio_430` (`>= 0.15`).",
        f"- **MeetingBank City Diversity (430 audio)**: {dict(aud_cities)}",
        f"- **SOB-Style Timestamped ALL-CAPS Audio Contexts**: **{aud_sob_style} / 430** (`{aud_sob_style/430:.1%}`)",
        f"- **Remaining Raw HTML Tables in Crafted Image**: **{img_html_rem} / 650** (HTML tables converted cleanly to Markdown)",
        "- **Recommended Phase 2 SFT & Eval Config**: `max_seq_len >= 16384`, `max_new_tokens >= 3072`.",
        f"- **Hard Schema Share (`depth >= 3` or array of objects)**: **{hard_pct:.1%}**",
        f"- **Audio Long-Horizon (`>= 20,000` chars)**: **{aud_long_pct:.1%}**",
        f"- **Image Docs with Non-ASCII / Accented Characters**: **{img_acc_pct:.1%}**",
        f"- **Repaired by Stage-2/Stage-3 Loop**: **{repaired_pct:.1%}** | **Dropped (Rejected)**: {len(rejected)}",
        f"- **Context Length (chars) [p25 / med / p75 / max]**:",
        f"  - Crafted Image (650): {[int(pd.Series([len(r['context']) for r in crafted_img_raw]).quantile(q)) for q in (0.25,0.5,0.75,1.0)]}",
        f"  - Crafted Audio (430): {[int(pd.Series([len(r['context']) for r in crafted_aud_raw]).quantile(q)) for q in (0.25,0.5,0.75,1.0)]}",
        "",
        "## Sample Crafted Records for Manual Inspection (5 OCR + 5 Audio)",
        "",
    ])

    samples = crafted_img_raw[:5] + crafted_aud_raw[:5]
    for idx, r in enumerate(samples, 1):
        lines.extend([
            f"### {idx}. `{r['modality']}` | `{r['record_id']}` | bucket=`{r.get('source_bucket')}` | repairs={r.get('repair_rounds', 0)}",
            f"- **Question**: {r['question']}",
            f"- **Context snippet**: `{r['context'][:300].replace(chr(10), ' ')}...`",
            "- **Schema**:",
            "```json",
            json.dumps(json.loads(r["json_schema"]), indent=2, ensure_ascii=False)[:900],
            "```",
            "- **Validated Output**:",
            "```json",
            json.dumps(json.loads(r["validated_output"]), indent=2, ensure_ascii=False)[:900],
            "```",
            "",
        ])

    (V2_DIR / "v2_data_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Verified train_v2={len(train_v2)}, val_v2={len(val_v2)}. Audit saved to {V2_DIR / 'v2_data_audit.md'}")


if __name__ == "__main__":
    main()
