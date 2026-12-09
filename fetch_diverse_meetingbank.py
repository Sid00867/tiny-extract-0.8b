import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

os.environ["HF_HUB_DISABLE_XET"] = "1"

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from modal_craft_v2 import ctx_prefix_hash
import verify_crafted_record as vcr

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "v2_data" / "raw_pools"
OUT_PATH = RAW_DIR / "raw_audio_diverse_mb.jsonl"
AUD_OUT = BASE_DIR / "v2_data" / "crafted_audio_430.jsonl"
SEED = 42
TARGET_POOL = 280


def norm_words(s: str) -> List[str]:
    s = re.sub(r"\{[^}]+\}", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def shingles(words: List[str], k: int = 8, stride: int = 4) -> Set[Tuple[str, ...]]:
    return {tuple(words[i : i + k]) for i in range(0, max(0, len(words) - k + 1), stride)}


def has_accented_alpha(s: str) -> bool:
    return any(ord(c) > 127 and c.isalpha() for c in s)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # Load existing hashes and test_663 audio shingles
    raw_leak_hashes, _ = vcr.load_leakage_sets()
    leak_hashes: Set[str] = set(raw_leak_hashes)
    existing_aud = [json.loads(l) for l in AUD_OUT.open("r", encoding="utf-8") if l.strip()] if AUD_OUT.exists() else []
    existing_pref_hashes: Set[str] = {ctx_prefix_hash(r["context"]) for r in existing_aud}
    existing_shingles: List[Set[Tuple[str, ...]]] = [
        shingles(norm_words(r["context"]), 8, 8) for r in existing_aud
    ]
    for r in existing_aud:
        leak_hashes.add(vcr.text_hash(r["context"]))

    test_manifest = json.loads((BASE_DIR / "sft_data" / "test_663_manifest.json").read_text(encoding="utf-8"))
    test_aud_ids = {str(r["record_id"]) for r in test_manifest["records"] if r["modality"] == "audio"}
    sob_aud_df = pq.read_table(BASE_DIR / "audio" / "train-00000-of-00001.parquet").to_pandas()
    test_aud_shingles = [
        shingles(norm_words(str(row["context"])), 8, 4)
        for _, row in sob_aud_df.iterrows()
        if str(row["record_id"]) in test_aud_ids
    ]

    # Collect non-LongBeach MeetingBank candidates across shards
    by_city_med: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_city_long: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for shard in (
        "default/train/0000.parquet",
        "default/validation/0000.parquet",
        "default/test/0000.parquet",
    ):
        try:
            p = hf_hub_download(
                repo_id="lytang/MeetingBank-transcript",
                filename=shard,
                repo_type="dataset",
                revision="refs/convert/parquet",
            )
        except Exception as exc:
            print(f"Skipping {shard}: {exc}")
            continue
        df = pq.read_table(p, columns=["meeting_id", "city", "source"]).to_pandas()
        print(f"Loaded {shard}: {len(df)} rows, cities={dict(df['city'].value_counts())}")
        for _, row in df.iterrows():
            city = str(row.get("city") or "").strip()
            if "longbeach" in city.lower():
                continue
            txt = str(row.get("source") or "").strip()
            if not (12000 <= len(txt) <= 60000):
                continue
            th = vcr.text_hash(txt)
            ph = ctx_prefix_hash(txt)
            if th in leak_hashes or ph in existing_pref_hashes:
                continue
            item = {
                "city": city,
                "meeting_id": str(row.get("meeting_id")),
                "txt": txt,
                "th": th,
                "ph": ph,
            }
            if len(txt) >= 25000:
                by_city_long[city].append(item)
            else:
                by_city_med[city].append(item)

    cities = sorted(set(by_city_med.keys()) | set(by_city_long.keys()))
    for c in cities:
        rng.shuffle(by_city_med[c])
        rng.shuffle(by_city_long[c])
        print(f"City {c}: med={len(by_city_med[c])}, long={len(by_city_long[c])}")

    # Round-robin across cities alternating med & long
    pool: List[Dict[str, Any]] = []
    seen_local_th: Set[str] = set(leak_hashes)
    seen_local_ph: Set[str] = set(existing_pref_hashes)
    med_idx = {c: 0 for c in cities}
    long_idx = {c: 0 for c in cities}
    want_long = True
    stalled = 0

    while len(pool) < TARGET_POOL and stalled < len(cities) * 2 + 2:
        picked_this_round = False
        for c in cities:
            if len(pool) >= TARGET_POOL:
                break
            src_list = by_city_long[c] if want_long else by_city_med[c]
            idx_map = long_idx if want_long else med_idx
            while idx_map[c] < len(src_list):
                cand = src_list[idx_map[c]]
                idx_map[c] += 1
                if cand["th"] in seen_local_th or cand["ph"] in seen_local_ph:
                    continue
                words = norm_words(cand["txt"])
                sh4 = shingles(words, 8, 4)
                if any(
                    sh4 and tsh and len(sh4 & tsh) / max(1, min(len(sh4), len(tsh))) >= 0.05
                    for tsh in test_aud_shingles
                ):
                    continue
                sh8 = shingles(words, 8, 8)
                if any(
                    sh8 and esh and len(sh8 & esh) / max(1, min(len(sh8), len(esh))) >= 0.15
                    for esh in existing_shingles
                ):
                    continue
                seen_local_th.add(cand["th"])
                seen_local_ph.add(cand["ph"])
                existing_shingles.append(sh8)

                is_long = len(cand["txt"]) >= 25000
                tags = ["hard_nested_array", "accented_names"] if has_accented_alpha(cand["txt"]) else ["hard_nested_array"]
                if is_long:
                    tags.append("long_horizon")
                pool.append({
                    "source_id": f"mb_div_{cand['city']}_{cand['meeting_id']}_{len(pool)}",
                    "source_dataset": "lytang/MeetingBank-transcript",
                    "source_bucket": "meetingbank_long" if is_long else "meetingbank_med",
                    "city": cand["city"],
                    "modality": "audio",
                    "stress_tags": tags,
                    "context": cand["txt"],
                })
                picked_this_round = True
                break
            want_long = not want_long
        if not picked_this_round:
            stalled += 1
            want_long = not want_long
        else:
            stalled = 0

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print(f"Saved {len(pool)} diverse non-LongBeach MeetingBank docs -> {OUT_PATH}")
    print("Pool city counts:", dict(Counter(r["city"] for r in pool)))
    print("Pool bucket counts:", dict(Counter(r["source_bucket"] for r in pool)))


if __name__ == "__main__":
    main()
