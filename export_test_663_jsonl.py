import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    manifest_path = base_dir / "sft_data" / "test_663_manifest.json"
    out_path = base_dir / "v2_data" / "test_663_resolved.jsonl"

    test_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lookup = {}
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
                "question_difficulty": str(row["question_difficulty"])
                if has_qdiff and pd.notna(row["question_difficulty"])
                else None,
                "context": str(row["context"]),
                "question": str(row["question"]),
                "json_schema": str(row["json_schema"]),
                "validated_output": str(row["validated_output"]),
            }

    test_records = [lookup[(it["modality"], str(it["record_id"]))] for it in test_manifest["records"]]
    assert len(test_records) == 663, f"Expected 663 records, got {len(test_records)}"
    counts = Counter(r["modality"] for r in test_records)
    assert counts == {"text": 500, "image": 105, "audio": 58}, f"Unexpected modality counts: {dict(counts)}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in test_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(test_records)} records to {out_path} ({dict(counts)})")


if __name__ == "__main__":
    main()
