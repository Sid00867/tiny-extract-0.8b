import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from modal_craft_v2 import ctx_prefix_hash
import verify_crafted_record as vcr

BASE_DIR = Path(__file__).resolve().parent
IMG_PATH = BASE_DIR / "v2_data" / "crafted_image_650.jsonl"
AUD_PATH = BASE_DIR / "v2_data" / "crafted_audio_430.jsonl"
SEED = 42

SPEAKER_LINE_RE = re.compile(r"^Speaker\s+(\d+)\s*:\s*(.*)$", re.IGNORECASE)

SOB_OPENERS = [
    "Summarize the key details from this meeting covering ",
    "What are the structured findings from this transcript regarding ",
    "Based on the meeting transcript, provide a structured breakdown of ",
    "Identify and organize the key information from this session on ",
]

Q_EXTRACT_ABOUT_RE = re.compile(
    r"^Extract\s+(?:the\s+following\s+|multiple\s+|all\s+)?structured\s+facts\s+"
    r"(?:from\s+(?:this|the)\s+(?:document|transcript)\s+)?"
    r"(?:about|regarding|covering|on)\s+",
    re.IGNORECASE,
)
Q_EXTRACT_COLON_RE = re.compile(
    r"^Extract\s+(?:the\s+following\s+|multiple\s+|all\s+)?structured\s+facts\s*"
    r"(?:from\s+(?:this|the)\s+(?:document|transcript))?\s*[:,.]\s*",
    re.IGNORECASE,
)
Q_EXTRACT_BARE_RE = re.compile(
    r"^Extract\s+(?:the\s+following\s+|multiple\s+|all\s+)?structured\s+(?:facts|details|information|data)\s+"
    r"(?:from\s+(?:this|the)\s+(?:document|transcript)\s*)?(?:to\s+capture\s+|including\s+|such\s+as\s+)?",
    re.IGNORECASE,
)


def to_sob_transcript(ctx: str, *, use_spk_code: bool) -> str:
    lines = ctx.splitlines()
    out_lines: List[str] = []
    cum_words = 0
    for line in lines:
        s = line.strip()
        if not s:
            continue
        secs = int(cum_words * 60 / 150)
        ts = f"[{secs // 60}:{secs % 60:02d}]"
        m = SPEAKER_LINE_RE.match(s)
        if m:
            num = int(m.group(1))
            rest = m.group(2).strip().upper()
            spk = f"SPK{num:03d}" if use_spk_code else f"SPEAKER {num}"
            out_lines.append(f"{ts} {spk}: {rest}" if rest else f"{ts} {spk}:")
        else:
            out_lines.append(s.upper())
        cum_words += len(s.split())
    return "\n".join(out_lines)


def rewrite_question_opening(q: str, rng: random.Random) -> Tuple[str, bool]:
    s = q.strip()
    if rng.random() > 0.72:
        return s, False
    opener = rng.choice(SOB_OPENERS)
    for pat in (Q_EXTRACT_ABOUT_RE, Q_EXTRACT_COLON_RE, Q_EXTRACT_BARE_RE):
        m = pat.match(s)
        if m:
            tail = s[m.end() :].lstrip()
            if not tail:
                return s, False
            return opener + tail, True
    return s, False


def main() -> None:
    rng = random.Random(SEED)
    img_rows = [json.loads(l) for l in IMG_PATH.open("r", encoding="utf-8") if l.strip()]
    aud_rows = [json.loads(l) for l in AUD_PATH.open("r", encoding="utf-8") if l.strip()]

    img_u = len({ctx_prefix_hash(r["context"]) for r in img_rows})
    aud_u = len({ctx_prefix_hash(r["context"]) for r in aud_rows})
    assert len(img_rows) == 650 and img_u == 650, f"Image mismatch: len={len(img_rows)}, uniq={img_u}"
    assert len(aud_rows) == 430 and aud_u == 430, f"Audio mismatch: len={len(aud_rows)}, uniq={aud_u}"

    indices = list(range(len(aud_rows)))
    rng.shuffle(indices)
    target_sob_idx = set(indices[: int(round(0.45 * len(aud_rows)))])

    sob_converted = 0
    sob_spk_code = 0
    sob_speaker_keep = 0
    sob_fallback = 0
    q_rewritten = 0

    for i, r in enumerate(aud_rows):
        sc = json.loads(r["json_schema"])
        vo = json.loads(r["validated_output"])
        q = r["question"]

        new_q, did_q = rewrite_question_opening(q, rng)
        if did_q:
            q = new_q
            q_rewritten += 1

        ctx = r["context"]
        if i in target_sob_idx:
            # Prefer SPK00N unless output explicitly references "Speaker N"
            prefer_code = "speaker " not in r["validated_output"].lower()
            trials = [prefer_code, False] if prefer_code else [False]
            converted = False
            for use_code in trials:
                cand_ctx = to_sob_transcript(ctx, use_spk_code=use_code)
                ok, _, meta = vcr.verify_record(
                    {
                        "record_id": r["record_id"],
                        "context": cand_ctx,
                        "question": q,
                        "json_schema": sc,
                        "validated_output": vo,
                    },
                    require_hard=True,
                    check_leakage=True,
                )
                g = meta.get("grounding") or {}
                if ok and g.get("prop_ratio", 1.0) >= 0.85 and g.get("num_ratio", 1.0) >= 0.85:
                    ctx = cand_ctx
                    r["meta"] = meta
                    r["audio_style"] = "sob_timestamp_caps"
                    converted = True
                    sob_converted += 1
                    if use_code:
                        sob_spk_code += 1
                    else:
                        sob_speaker_keep += 1
                    break
            if not converted:
                sob_fallback += 1
                r.setdefault("audio_style", "meetingbank_clean")
        else:
            r.setdefault("audio_style", "meetingbank_clean")

        r["question"] = q
        r["context"] = ctx

    with AUD_PATH.open("w", encoding="utf-8") as f:
        for r in aud_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Audio style augmentation complete: N={len(aud_rows)}, sob_converted={sob_converted} "
        f"(SPK00N={sob_spk_code}, SPEAKER_N={sob_speaker_keep}, fallback={sob_fallback}), "
        f"questions_diversified={q_rewritten}"
    )


if __name__ == "__main__":
    main()
