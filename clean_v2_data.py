import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from jsonschema import Draft7Validator

from modal_craft_v2 import align_nullable_schema, canonicalize_schema_strict, ctx_prefix_hash
import verify_crafted_record as vcr

BASE_DIR = Path(__file__).resolve().parent
V2_DIR = BASE_DIR / "v2_data"
BACKUP_DIR = V2_DIR / "backup_pre_clean"
IMG_PATH = V2_DIR / "crafted_image_650.jsonl"
AUD_PATH = V2_DIR / "crafted_audio_430.jsonl"

PLACEHOLDER_STRINGS = {
    "n/a",
    "na",
    "not specified",
    "not mentioned",
    "not stated",
    "unknown",
    "tbd",
    "none",
}


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: List[List[str]] = []
        self._in_tr = False
        self._in_cell = False
        self._colspan = 1
        self._cell_parts: List[str] = []
        self._cur_row: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._in_tr = True
            self._cur_row = []
        elif t in ("td", "th") and self._in_tr:
            self._in_cell = True
            self._cell_parts = []
            self._colspan = 1
            for k, v in attrs:
                if k.lower() == "colspan" and v and v.isdigit():
                    self._colspan = max(1, min(int(v), 12))
        elif t == "br" and self._in_cell:
            self._cell_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            text = re.sub(r"\s+", " ", "".join(self._cell_parts)).strip().replace("|", "\\|")
            self._cur_row.append(text)
            for _ in range(self._colspan - 1):
                self._cur_row.append("")
            self._in_cell = False
        elif t == "tr" and self._in_tr:
            if any(c != "" for c in self._cur_row) or self._cur_row:
                self.rows.append(self._cur_row)
            self._in_tr = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_parts.append(data)


def convert_single_html_table(html_block: str) -> Optional[str]:
    parser = _TableParser()
    parser.feed(html_block)
    parser.close()
    rows = [r for r in parser.rows if any(c.strip() for c in r)]
    if not rows:
        return None
    max_cols = max(len(r) for r in rows)
    if max_cols == 0:
        return None
    norm = [r + [""] * (max_cols - len(r)) for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * max_cols) + " |"]
    for r in norm[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def convert_html_tables_in_context(ctx: str) -> Tuple[str, bool]:
    if "<table" not in ctx.lower() and "<td" not in ctx.lower():
        return ctx, False

    changed = False

    def _repl(match: re.Match) -> str:
        nonlocal changed
        md = convert_single_html_table(match.group(0))
        if md:
            changed = True
            return "\n" + md + "\n"
        return match.group(0)

    new_ctx = re.sub(r"<table\b[^>]*>.*?</table>", _repl, ctx, flags=re.IGNORECASE | re.DOTALL)
    # Clean excessive blank lines introduced by replacement
    if changed:
        new_ctx = re.sub(r"\n{3,}", "\n\n", new_ctx).strip()
    return new_ctx, changed


def clean_placeholders(vo: Any, sc: Dict[str, Any], ctx: str) -> Tuple[Any, int]:
    ctx_words = set(re.findall(r"[a-z]+", ctx.lower()))
    ctx_low = ctx.lower()
    replaced = 0

    def _in_ctx(s_low: str) -> bool:
        if " " in s_low or "/" in s_low:
            return s_low in ctx_low
        return s_low in ctx_words

    def _walk(node: Any, sub_sc: Optional[Dict[str, Any]]) -> Any:
        nonlocal replaced
        if isinstance(node, dict):
            props = sub_sc.get("properties", {}) if isinstance(sub_sc, dict) else {}
            out = {}
            for k, v in node.items():
                child_sc = props.get(k) if isinstance(props, dict) else None
                out[k] = _walk(v, child_sc)
            return out
        if isinstance(node, list):
            item_sc = sub_sc.get("items") if isinstance(sub_sc, dict) else None
            return [_walk(x, item_sc if isinstance(item_sc, dict) else None) for x in node]
        if isinstance(node, str):
            s_low = node.strip().lower()
            if s_low in PLACEHOLDER_STRINGS and not _in_ctx(s_low):
                # Do not null out enum-constrained fields unless null is permitted in enum
                if isinstance(sub_sc, dict) and "enum" in sub_sc and None not in sub_sc["enum"]:
                    return node
                replaced += 1
                return None
        return node

    cleaned = _walk(vo, sc)
    return cleaned, replaced


def process_rows(
    rows: List[Dict[str, Any]],
    *,
    is_audio: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    stats = {
        "input": len(rows),
        "dropped_qmsum": 0,
        "html_converted": 0,
        "html_fallback": 0,
        "placeholders_nulled": 0,
        "dropped_low_grounding": 0,
        "dropped_verify_fail": 0,
        "dropped_dup": 0,
        "kept": 0,
    }
    kept_rows: List[Dict[str, Any]] = []
    seen_hashes = set()

    for r in rows:
        if is_audio and r.get("source_bucket") not in ("meetingbank_med", "meetingbank_long"):
            stats["dropped_qmsum"] += 1
            continue

        ctx = r["context"]
        h = ctx_prefix_hash(ctx)
        if h in seen_hashes:
            stats["dropped_dup"] += 1
            continue

        sc = canonicalize_schema_strict(json.loads(r["json_schema"]))
        vo = json.loads(r["validated_output"])

        # Fix #8: HTML tables -> Markdown tables (for image rows)
        if not is_audio:
            md_ctx, did_conv = convert_html_tables_in_context(ctx)
            if did_conv:
                test_ok, _, test_meta = vcr.verify_record(
                    {
                        "record_id": r["record_id"],
                        "context": md_ctx,
                        "question": r["question"],
                        "json_schema": sc,
                        "validated_output": vo,
                    },
                    require_hard=True,
                    check_leakage=True,
                )
                g_t = test_meta.get("grounding") or {}
                if test_ok and g_t.get("prop_ratio", 1.0) >= 0.85 and g_t.get("num_ratio", 1.0) >= 0.85:
                    ctx = md_ctx
                    stats["html_converted"] += 1
                else:
                    stats["html_fallback"] += 1

        # Fix #10: Placeholder strings -> null (only if not literally in context)
        vo_clean, n_rep = clean_placeholders(vo, sc, ctx)
        if n_rep > 0:
            sc_cand = json.loads(json.dumps(sc))
            align_nullable_schema(sc_cand, vo_clean)
            try:
                Draft7Validator.check_schema(sc_cand)
                Draft7Validator(sc_cand).validate(vo_clean)
                sc = sc_cand
                vo = vo_clean
                stats["placeholders_nulled"] += n_rep
            except Exception:
                pass

        # Full Stage-2 re-verification + Fix #9 strict grounding floor (>= 0.85)
        ok, errs, meta = vcr.verify_record(
            {
                "record_id": r["record_id"],
                "context": ctx,
                "question": r["question"],
                "json_schema": sc,
                "validated_output": vo,
            },
            require_hard=True,
            check_leakage=True,
        )
        if not ok:
            stats["dropped_verify_fail"] += 1
            continue

        g = meta.get("grounding") or {}
        if g.get("prop_ratio", 1.0) < 0.85 or g.get("num_ratio", 1.0) < 0.85:
            stats["dropped_low_grounding"] += 1
            continue

        new_rec = dict(r)
        new_rec["context"] = ctx
        new_rec["json_schema"] = json.dumps(sc, ensure_ascii=False)
        new_rec["validated_output"] = json.dumps(vo, ensure_ascii=False)
        new_rec["meta"] = meta
        kept_rows.append(new_rec)
        seen_hashes.add(h)

    stats["kept"] = len(kept_rows)
    return kept_rows, stats


def main() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if not (BACKUP_DIR / IMG_PATH.name).exists():
        shutil.copy2(IMG_PATH, BACKUP_DIR / IMG_PATH.name)
    if not (BACKUP_DIR / AUD_PATH.name).exists():
        shutil.copy2(AUD_PATH, BACKUP_DIR / AUD_PATH.name)

    img_rows = [json.loads(l) for l in IMG_PATH.open("r", encoding="utf-8") if l.strip()]
    aud_rows = [json.loads(l) for l in AUD_PATH.open("r", encoding="utf-8") if l.strip()]

    cleaned_img, img_stats = process_rows(img_rows, is_audio=False)
    cleaned_aud, aud_stats = process_rows(aud_rows, is_audio=True)

    with IMG_PATH.open("w", encoding="utf-8") as f:
        for r in cleaned_img:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with AUD_PATH.open("w", encoding="utf-8") as f:
        for r in cleaned_aud:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("IMAGE CLEANUP STATS:", json.dumps(img_stats))
    print("AUDIO CLEANUP STATS:", json.dumps(aud_stats))


if __name__ == "__main__":
    main()
