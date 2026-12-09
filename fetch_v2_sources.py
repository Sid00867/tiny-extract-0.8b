import hashlib
import json
import os
import re
import unicodedata

os.environ["HF_HUB_DISABLE_XET"] = "1"

from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "v2_data" / "raw_pools"

AMI_ID_RE = re.compile(r"(?:^|[^a-z0-9])(ami|es20\d+|is10\d+|ts30\d+|ib40\d+|en20\d+|in10\d+)(?:[^a-z0-9]|$)", re.I)
AMI_TEXT_RE = re.compile(r"\b(MEE\d+|FEE\d+|MIO\d+|FIO\d+|MTD\d+|FTD\d+)\b")


class TableHTMLToMarkdown(HTMLParser):
    def __init__(self, cell_texts: Optional[List[str]] = None) -> None:
        super().__init__()
        self.rows: List[List[str]] = []
        self._cur_row: Optional[List[str]] = None
        self._cur_cell: Optional[List[str]] = None
        self._in_cell = False
        self._cell_texts = cell_texts
        self._cell_idx = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th") and self._cur_row is not None:
            self._cur_cell = []
            self._in_cell = True

    def handle_data(self, data: str) -> None:
        if self._in_cell and self._cur_cell is not None:
            self._cur_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell and self._cur_row is not None and self._cur_cell is not None:
            cell_txt = " ".join("".join(self._cur_cell).split()).replace("|", "/")
            if not cell_txt and self._cell_texts is not None and self._cell_idx < len(self._cell_texts):
                cell_txt = " ".join(self._cell_texts[self._cell_idx].split()).replace("|", "/")
            self._cell_idx += 1
            self._cur_row.append(cell_txt)
            self._cur_cell = None
            self._in_cell = False
        elif t == "tr" and self._cur_row is not None:
            if any(c for c in self._cur_row):
                self.rows.append(self._cur_row)
            self._cur_row = None

    def to_markdown(self) -> str:
        if not self.rows:
            return ""
        max_cols = max(len(r) for r in self.rows)
        if max_cols == 0:
            return ""
        norm_rows = [r + [""] * (max_cols - len(r)) for r in self.rows]
        lines = ["| " + " | ".join(norm_rows[0]) + " |", "| " + " | ".join(["---"] * max_cols) + " |"]
        for r in norm_rows[1:]:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)


def html_to_markdown(html_str: str, cell_texts: Optional[List[str]] = None) -> str:
    parser = TableHTMLToMarkdown(cell_texts=cell_texts)
    parser.feed(html_str)
    parser.close()
    return parser.to_markdown()


def text_hash(s: str) -> str:
    norm = " ".join(unicodedata.normalize("NFC", s).split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def has_accented_alpha(s: str) -> bool:
    return any(ord(c) > 127 and c.isalpha() for c in s)


def load_sob_hashes() -> Set[str]:
    hashes: Set[str] = set()
    for rel in [
        Path("data") / "test-00000-of-00001.parquet",
        Path("image") / "train-00000-of-00001.parquet",
        Path("audio") / "train-00000-of-00001.parquet",
    ]:
        p = BASE_DIR / rel
        if p.exists():
            df = pq.read_table(p, columns=["context"]).to_pandas()
            for ctx in df["context"]:
                hashes.add(text_hash(str(ctx)))
    return hashes


def is_ami_meeting(row: Dict[str, Any], text: str) -> bool:
    rid = str(row.get("id", "")) + " " + str(row.get("pid", ""))
    if AMI_ID_RE.search(rid):
        return True
    head = text[:1500]
    if AMI_TEXT_RE.search(head):
        return True
    low = head.lower()
    if "remote control" in low and ("industrial designer" in low or "marketing" in low or "project manager" in low):
        return True
    return False


def download_parquet_shard(repo_id: str, filename: str) -> Path:
    print(f"  Downloading {repo_id} :: {filename}...", flush=True)
    p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", revision="refs/convert/parquet")
    return Path(p)


def fetch_image_pool(seen_hashes: Set[str]) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "olm_table": [],
        "olm_accented": [],
        "olm_docs": [],
        "olm_books": [],
    }
    caps = {"olm_table": 200, "olm_accented": 150, "olm_docs": 100, "olm_books": 150}

    print("[Image] Fetching allenai/olmOCR-mix-1025 (00_documents/train/0000.parquet)...", flush=True)
    p_docs = download_parquet_shard("allenai/olmOCR-mix-1025", "00_documents/train/0000.parquet")
    df_docs = pq.read_table(
        p_docs,
        columns=["id", "primary_language", "is_rotation_valid", "is_table", "natural_text"],
    ).to_pandas()
    for _, row in df_docs.iterrows():
        if (
            len(buckets["olm_table"]) >= caps["olm_table"]
            and len(buckets["olm_accented"]) >= caps["olm_accented"]
            and len(buckets["olm_docs"]) >= caps["olm_docs"]
        ):
            break
        if row.get("primary_language") != "en" or row.get("is_rotation_valid") is False:
            continue
        txt = str(row.get("natural_text") or "").strip()
        if not (1500 <= len(txt) <= 10000):
            continue
        h = text_hash(txt)
        if h in seen_hashes:
            continue

        is_table = bool(row.get("is_table"))
        accented = has_accented_alpha(txt)

        if is_table and len(buckets["olm_table"]) < caps["olm_table"]:
            bkey = "olm_table"
        elif accented and len(buckets["olm_accented"]) < caps["olm_accented"]:
            bkey = "olm_accented"
        elif len(buckets["olm_docs"]) < caps["olm_docs"]:
            bkey = "olm_docs"
        else:
            continue

        seen_hashes.add(h)
        tags = ["hard_nested_array"]
        if is_table:
            tags.append("numeric_table")
        if accented:
            tags.append("accented_names")
        buckets[bkey].append({
            "source_id": f"olm1025_doc_{row.get('id')}_{len(buckets[bkey])}",
            "source_dataset": "allenai/olmOCR-mix-1025",
            "source_bucket": bkey,
            "modality": "image",
            "stress_tags": tags,
            "context": txt,
        })

    print("[Image] Fetching allenai/olmOCR-mix-1025 (01_books/train/0000.parquet)...", flush=True)
    p_books = download_parquet_shard("allenai/olmOCR-mix-1025", "01_books/train/0000.parquet")
    df_books = pq.read_table(
        p_books,
        columns=["id", "primary_language", "is_rotation_valid", "natural_text"],
    ).to_pandas()
    for _, row in df_books.iterrows():
        if len(buckets["olm_books"]) >= caps["olm_books"]:
            break
        if row.get("primary_language") != "en" or row.get("is_rotation_valid") is False:
            continue
        txt = str(row.get("natural_text") or "").strip()
        if not (1500 <= len(txt) <= 10000):
            continue
        h = text_hash(txt)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        tags = ["hard_nested_array"]
        if has_accented_alpha(txt):
            tags.append("accented_names")
        buckets["olm_books"].append({
            "source_id": f"olm1025_book_{row.get('id')}_{len(buckets['olm_books'])}",
            "source_dataset": "allenai/olmOCR-mix-1025",
            "source_bucket": "olm_books",
            "modality": "image",
            "stress_tags": tags,
            "context": txt,
        })

    for bkey, items in buckets.items():
        print(f"  {bkey}: {len(items)}", flush=True)
        pool.extend(items)

    print("[Image] Fetching docling-project/FinTabNet_OTSL (default/train/0000.parquet)...", flush=True)
    p_fin = download_parquet_shard("docling-project/FinTabNet_OTSL", "default/train/0000.parquet")
    df_fin = pq.read_table(
        p_fin,
        columns=["filename", "imgid", "cells", "html_restored", "html", "rows", "cols"],
    ).to_pandas()

    def to_html_str(val: Any) -> str:
        if val is None:
            return ""
        if isinstance(val, str):
            return val
        if hasattr(val, "tolist"):
            val = val.tolist()
        if isinstance(val, (list, tuple)):
            return "".join(str(x) for x in val)
        return str(val)

    def extract_cell_texts(cells_val: Any) -> List[str]:
        if cells_val is None:
            return []
        if hasattr(cells_val, "tolist"):
            cells_val = cells_val.tolist()
        if not cells_val:
            return []
        inner = cells_val[0] if isinstance(cells_val[0], (list, tuple)) or hasattr(cells_val[0], "tolist") else cells_val
        if hasattr(inner, "tolist"):
            inner = inner.tolist()
        texts: List[str] = []
        for c in inner:
            if isinstance(c, dict):
                toks = c.get("tokens")
                if hasattr(toks, "tolist"):
                    toks = toks.tolist()
                texts.append("".join(str(t) for t in (toks or [])))
        return texts

    fin_items: List[Dict[str, Any]] = []
    for _, row in df_fin.iterrows():
        if len(fin_items) >= 250:
            break
        html_src = to_html_str(row.get("html_restored")) or to_html_str(row.get("html"))
        if not html_src:
            continue
        cell_texts = extract_cell_texts(row.get("cells"))
        md = html_to_markdown(html_src, cell_texts=cell_texts)
        if not (450 <= len(md) <= 8000):
            continue
        if md.count("\n") < 5:
            continue
        header_meta = f"Document Table: {row.get('filename', 'financial_table')} (Rows: {row.get('rows')}, Cols: {row.get('cols')})\n\n"
        txt = header_meta + md
        h = text_hash(txt)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        fin_items.append({
            "source_id": f"fintabnet_{row.get('imgid')}_{len(fin_items)}",
            "source_dataset": "docling-project/FinTabNet_OTSL",
            "source_bucket": "fintabnet",
            "modality": "image",
            "stress_tags": ["hard_nested_array", "numeric_table"],
            "context": txt,
        })
    print(f"  fintabnet: {len(fin_items)}", flush=True)
    pool.extend(fin_items)
    return pool


def fetch_audio_pool(seen_hashes: Set[str]) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []

    print("[Audio] Fetching pszemraj/qmsum-cleaned (default/train & validation, excluding AMI)...", flush=True)
    qmsum_items: List[Dict[str, Any]] = []
    ami_skipped = 0
    for shard in ("default/train/0000.parquet", "default/validation/0000.parquet"):
        if len(qmsum_items) >= 170:
            break
        p_qm = download_parquet_shard("pszemraj/qmsum-cleaned", shard)
        df_qm = pq.read_table(p_qm, columns=["id", "pid", "input"]).to_pandas()
        for _, row in df_qm.iterrows():
            if len(qmsum_items) >= 170:
                break
            txt = str(row.get("input") or "").strip()
            if not (10000 <= len(txt) <= 60000):
                continue
            if is_ami_meeting(row.to_dict(), txt):
                ami_skipped += 1
                continue
            h = text_hash(txt)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            tags = ["hard_nested_array"]
            if len(txt) >= 20000:
                tags.append("long_horizon")
            if has_accented_alpha(txt):
                tags.append("accented_names")
            qmsum_items.append({
                "source_id": f"qmsum_{row.get('id')}_{row.get('pid')}_{len(qmsum_items)}",
                "source_dataset": "pszemraj/qmsum-cleaned",
                "source_bucket": "qmsum_non_ami",
                "modality": "audio",
                "stress_tags": tags,
                "context": txt,
            })
    print(f"  qmsum_non_ami: {len(qmsum_items)} (skipped {ami_skipped} AMI rows)", flush=True)
    pool.extend(qmsum_items)

    target_mb = 550 - len(qmsum_items)
    mb_long: List[Dict[str, Any]] = []
    mb_med: List[Dict[str, Any]] = []
    long_already = sum(1 for x in qmsum_items if len(x["context"]) >= 20000)
    need_long = max(0, int(0.45 * 550) - long_already)
    need_med = target_mb - need_long

    print(f"[Audio] Fetching lytang/MeetingBank-transcript (default/train/0000.parquet) targeting {need_long} long + {need_med} med...", flush=True)
    p_mb = download_parquet_shard("lytang/MeetingBank-transcript", "default/train/0000.parquet")
    df_mb = pq.read_table(p_mb, columns=["meeting_id", "city", "source"]).to_pandas()
    for _, row in df_mb.iterrows():
        if len(mb_long) >= need_long and len(mb_med) >= need_med:
            break
        txt = str(row.get("source") or "").strip()
        if not (10000 <= len(txt) <= 60000):
            continue
        h = text_hash(txt)
        if h in seen_hashes:
            continue
        is_long = len(txt) >= 20000
        if is_long and len(mb_long) < need_long:
            bucket = mb_long
        elif not is_long and len(mb_med) < need_med:
            bucket = mb_med
        elif len(mb_long) + len(mb_med) < target_mb:
            bucket = mb_long if is_long else mb_med
        else:
            continue

        seen_hashes.add(h)
        tags = ["hard_nested_array", "accented_names"] if has_accented_alpha(txt) else ["hard_nested_array"]
        if is_long:
            tags.append("long_horizon")
        bucket.append({
            "source_id": f"mb_{row.get('city', 'city')}_{row.get('meeting_id')}_{len(mb_long) + len(mb_med)}",
            "source_dataset": "lytang/MeetingBank-transcript",
            "source_bucket": "meetingbank_long" if is_long else "meetingbank_med",
            "modality": "audio",
            "stress_tags": tags,
            "context": txt,
        })

    print(f"  meetingbank_long: {len(mb_long)}, meetingbank_med: {len(mb_med)}", flush=True)
    pool.extend(mb_long)
    pool.extend(mb_med)
    return pool[:550]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes = load_sob_hashes()
    print(f"Loaded {len(seen_hashes)} existing SOB context hashes for anti-leakage dedup.", flush=True)

    img_pool = fetch_image_pool(seen_hashes)
    aud_pool = fetch_audio_pool(seen_hashes)

    img_path = OUT_DIR / "raw_image_pool.jsonl"
    aud_path = OUT_DIR / "raw_audio_pool.jsonl"
    with img_path.open("w", encoding="utf-8") as f:
        for r in img_pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with aud_path.open("w", encoding="utf-8") as f:
        for r in aud_pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    aud_long_pct = sum(1 for r in aud_pool if len(r["context"]) >= 20000) / max(1, len(aud_pool))
    img_acc_pct = sum(1 for r in img_pool if "accented_names" in r["stress_tags"]) / max(1, len(img_pool))
    print(f"\nSaved image pool: {len(img_pool)} -> {img_path} (accented={img_acc_pct:.1%})", flush=True)
    print(f"Saved audio pool: {len(aud_pool)} -> {aud_path} (long>=20k={aud_long_pct:.1%})", flush=True)


if __name__ == "__main__":
    main()
