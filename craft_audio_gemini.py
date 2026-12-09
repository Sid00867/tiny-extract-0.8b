import asyncio
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import httpx

from clean_v2_data import clean_placeholders, convert_html_tables_in_context
from modal_craft_v2 import (
    GEN_SYSTEM,
    VER_SYSTEM,
    align_nullable_schema,
    canonicalize_schema_strict,
    ctx_prefix_hash,
    extract_json_obj,
    make_gen_user,
    make_ver_user,
)
import verify_crafted_record as vcr

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
RAW_IMG = BASE_DIR / "v2_data" / "raw_pools" / "raw_image_pool.jsonl"
RAW_DIV_AUD = BASE_DIR / "v2_data" / "raw_pools" / "raw_audio_diverse_mb.jsonl"
IMG_OUT = BASE_DIR / "v2_data" / "crafted_image_650.jsonl"
AUD_OUT = BASE_DIR / "v2_data" / "crafted_audio_430.jsonl"
REJ_OUT = BASE_DIR / "v2_data" / "rejected.jsonl"

MODEL_ID = "gemini-3.5-flash-lite"
GEMINI_URL = f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL_ID}:generateContent"
TARGET_IMAGE = 650
TARGET_AUDIO = 430
CONCURRENCY = 6
MAX_CONTEXT_CHARS = 96000
TRUNC_MARKER = "\n\n...[TRANSCRIPT_TRUNCATED_FOR_CONTEXT_BUDGET]...\n\n"

SOB_QUESTION_STYLE_HINT = (
    "\nStyle requirement for \"question\": Vary your phrasing naturally using analytical SOB openings "
    "(e.g., \"Summarize the key details from...\", \"What are the main decisions and metrics regarding...\", "
    "\"Based on the meeting transcript, provide a structured breakdown of...\", "
    "\"Identify and organize the key elements from...\"). "
    "Do NOT start the question with \"Extract structured facts\" or \"Extract the following structured facts\"."
)


class QuotaOrAuthError(Exception):
    pass


def load_gemini_key() -> str:
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    val = os.environ.get("GEMINI_API_KEY", "").strip()
    if val:
        return val
    raise RuntimeError("GEMINI_API_KEY not found in .env or environment")


def truncate_context_chars(context: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    if len(context) <= max_chars:
        return context
    half = (max_chars - len(TRUNC_MARKER)) // 2
    return context[:half] + TRUNC_MARKER + context[-half:]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]


async def call_gemini(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    top_p: Optional[float] = None,
    fatal_event: asyncio.Event,
) -> str:
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    gen_cfg: Dict[str, Any] = {
        "responseMimeType": "application/json",
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if top_p is not None:
        gen_cfg["topP"] = top_p

    payload: Dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }

    for attempt in range(7):
        if fatal_event.is_set():
            raise QuotaOrAuthError("Gemini quota or auth stopped run")

        async with sem:
            if fatal_event.is_set():
                raise QuotaOrAuthError("Gemini quota or auth stopped run")
            try:
                resp = await client.post(GEMINI_URL, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == 6:
                    raise RuntimeError(f"Network error: {exc}") from exc
                await asyncio.sleep((2 ** attempt) + random.uniform(0.3, 1.0))
                continue

        body_low = resp.text.lower()
        if resp.status_code in (401, 402, 403):
            print(f"[GEMINI FATAL] HTTP {resp.status_code}: {resp.text[:300]}", flush=True)
            fatal_event.set()
            raise QuotaOrAuthError(f"HTTP {resp.status_code}: {resp.text[:240]}")

        if resp.status_code == 429:
            if any(tok in body_low for tok in ("billing", "exhausted daily", "spending cap", "quota exceeded permanently")):
                print(f"[GEMINI FATAL] HTTP 429 Quota exhausted: {resp.text[:300]}", flush=True)
                fatal_event.set()
                raise QuotaOrAuthError(f"Quota exhausted: {resp.text[:240]}")
            if attempt == 6:
                raise RuntimeError(f"Rate limited 429: {resp.text[:240]}")
            await asyncio.sleep(min(45.0, (2 ** attempt) * 1.5 + random.uniform(0.5, 2.5)))
            continue

        if resp.status_code in (500, 502, 503, 504):
            if attempt == 6:
                raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:240]}")
            await asyncio.sleep((2 ** attempt) + random.uniform(0.4, 1.2))
            continue

        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        if "error" in data and data["error"]:
            raise RuntimeError(f"API error: {json.dumps(data['error'])[:240]}")

        candidates = data.get("candidates") or []
        if not candidates:
            if attempt == 6:
                raise RuntimeError(f"No candidates in response: {resp.text[:240]}")
            await asyncio.sleep(1.5 + attempt)
            continue

        parts = candidates[0].get("content", {}).get("parts") or []
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
        if not texts:
            if attempt == 6:
                raise RuntimeError("Empty parts in Gemini response")
            await asyncio.sleep(1.0 + attempt)
            continue
        return "\n".join(texts)

    raise RuntimeError("Exhausted Gemini retries")


async def process_one_doc(
    doc: Dict[str, Any],
    modality: str,
    out_path: Path,
    target_count: int,
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    api_key: str,
    state: Dict[str, Any],
    write_lock: asyncio.Lock,
    fatal_event: asyncio.Event,
    done_event: asyncio.Event,
) -> None:
    raw_ctx = doc["context"]
    if modality == "image":
        raw_ctx, _ = convert_html_tables_in_context(raw_ctx)
    eff_ctx = truncate_context_chars(raw_ctx) if modality == "audio" else raw_ctx
    pref_hash = ctx_prefix_hash(eff_ctx)
    uid = f"{doc['source_id']}__{pref_hash[:8]}"

    prior_obj: Optional[Dict[str, Any]] = None
    last_errors: List[str] = []

    for round_idx in range(3):
        if fatal_event.is_set() or done_event.is_set():
            return

        gen_user = make_gen_user(
            doc,
            modality,
            prior_obj=prior_obj if round_idx > 0 else None,
            errs=last_errors if round_idx > 0 else None,
        )(eff_ctx)
        if modality == "audio":
            gen_user = gen_user + SOB_QUESTION_STYLE_HINT

        try:
            raw_gen = await call_gemini(
                client,
                sem,
                api_key,
                GEN_SYSTEM,
                gen_user,
                temperature=0.2,
                top_p=0.95,
                max_tokens=8192,
                fatal_event=fatal_event,
            )
        except QuotaOrAuthError:
            return
        except Exception as exc:
            last_errors = [f"[Stage1] API/gen failure: {str(exc)[:180]}"]
            continue

        parsed = extract_json_obj(raw_gen)
        if not parsed:
            last_errors = ["[Stage1] Output was not a valid JSON object"]
            continue

        q = parsed.get("question")
        sc = parsed.get("json_schema") or parsed.get("json_schema_str")
        vo = parsed.get("validated_output") or parsed.get("validated_output_str")
        if isinstance(sc, str):
            try:
                sc = json.loads(sc)
            except Exception:
                pass
        if isinstance(sc, dict):
            sc = canonicalize_schema_strict(sc)
        if isinstance(vo, str):
            try:
                vo = json.loads(vo)
            except Exception:
                pass
        if isinstance(sc, dict) and isinstance(vo, dict):
            vo, _ = clean_placeholders(vo, sc, eff_ctx)
            align_nullable_schema(sc, vo)

        norm_cand = {"question": q, "json_schema": sc, "validated_output": vo}
        prior_obj = norm_cand

        ok2, errs2, meta2 = vcr.verify_record(
            {
                "record_id": uid,
                "context": eff_ctx,
                "question": q,
                "json_schema": sc,
                "validated_output": vo,
            },
            require_hard=True,
            check_leakage=True,
        )
        g2 = meta2.get("grounding") or {}
        if ok2 and (g2.get("prop_ratio", 1.0) < 0.85 or g2.get("num_ratio", 1.0) < 0.85):
            ok2 = False
            errs2.append(
                f"Low grounding floor: prop_ratio={g2.get('prop_ratio')}, num_ratio={g2.get('num_ratio')}"
            )

        if not ok2:
            last_errors = [f"[Stage2] {e}" for e in errs2]
            continue

        if fatal_event.is_set() or done_event.is_set():
            return

        ver_user = make_ver_user(
            str(q),
            json.dumps(sc, ensure_ascii=False),
            json.dumps(vo, ensure_ascii=False),
        )(eff_ctx)
        try:
            raw_ver = await call_gemini(
                client,
                sem,
                api_key,
                VER_SYSTEM,
                ver_user,
                temperature=0.0,
                max_tokens=2048,
                fatal_event=fatal_event,
            )
        except QuotaOrAuthError:
            return
        except Exception as exc:
            last_errors = [f"[Stage3] API/ver failure: {str(exc)[:180]}"]
            continue

        vparsed = extract_json_obj(raw_ver) or {}
        verdict = str(vparsed.get("verdict") or "FAIL").upper()
        if verdict == "PASS":
            ctx_hash = hashlib.sha256(eff_ctx.encode("utf-8")).hexdigest()
            rec = {
                "record_id": f"v2_{modality}_{ctx_hash[:16]}",
                "source_id": uid,
                "source_dataset": doc["source_dataset"],
                "source_bucket": doc["source_bucket"],
                "modality": modality,
                "stress_tags": doc.get("stress_tags", []),
                "schema_complexity": meta2["schema_complexity"],
                "question_difficulty": "hard",
                "context": eff_ctx,
                "question": str(q).strip(),
                "json_schema": json.dumps(sc, ensure_ascii=False),
                "validated_output": json.dumps(vo, ensure_ascii=False),
                "repair_rounds": round_idx,
                "crafted_by": f"gemini_{MODEL_ID}",
                "meta": meta2,
            }
            async with write_lock:
                if pref_hash in state["done_hashes"] or state["verified_count"] >= target_count:
                    done_event.set()
                    return
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                state["done_hashes"].add(pref_hash)
                state["verified_count"] += 1
                state["added"] += 1
                vc = state["verified_count"]
                if vc >= target_count:
                    done_event.set()
                if state["added"] % 10 == 0 or vc >= target_count:
                    elapsed = round(time.perf_counter() - state["t0"], 1)
                    print(
                        f"[GEMINI-{modality.upper()}] saved {vc}/{target_count} (+{state['added']}, rej={state['rejected']}) in {elapsed}s",
                        flush=True,
                    )
            return

        if not vparsed:
            issues = [f"Unparsed verifier output: {raw_ver.strip()[:240]}"]
        else:
            issues = vparsed.get("issues") or ["Failed Stage-3 audit"]
        last_errors = [f"[Stage3] {iss}" for iss in issues[:4]]

    if fatal_event.is_set() or done_event.is_set():
        return

    rej = {
        "source_id": uid,
        "modality": modality,
        "source_bucket": doc.get("source_bucket"),
        "errors": last_errors or ["Dropped after max repair rounds"],
    }
    async with write_lock:
        with REJ_OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rej, ensure_ascii=False) + "\n")
            f.flush()
        state["rejected"] += 1


async def craft_modality(
    client: httpx.AsyncClient,
    api_key: str,
    modality: str,
    raw_path: Path,
    out_path: Path,
    target_count: int,
    fatal_event: asyncio.Event,
) -> bool:
    existing = load_jsonl(out_path)
    done_hashes: Set[str] = {ctx_prefix_hash(r["context"]) for r in existing}
    unique_saved = len(done_hashes)
    if unique_saved >= target_count:
        print(f"[{modality}] Already at {unique_saved}/{target_count} unique rows.")
        return True

    raw_pool = load_jsonl(raw_path)
    work_docs: List[Dict[str, Any]] = []
    seen_pool: Set[str] = set(done_hashes)
    for d in raw_pool:
        ctx_chk = convert_html_tables_in_context(d["context"])[0] if modality == "image" else d["context"]
        h = ctx_prefix_hash(ctx_chk)
        if h in seen_pool:
            continue
        seen_pool.add(h)
        work_docs.append(d)

    print(
        f"[{modality}] Starting Gemini ({MODEL_ID}) craft: existing={unique_saved}/{target_count}, queue={len(work_docs)}",
        flush=True,
    )
    if not work_docs:
        return False

    queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
    for d in work_docs:
        queue.put_nowait(d)

    state: Dict[str, Any] = {
        "done_hashes": done_hashes,
        "verified_count": unique_saved,
        "added": 0,
        "rejected": 0,
        "t0": time.perf_counter(),
    }
    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(CONCURRENCY)
    done_event = asyncio.Event()

    async def worker() -> None:
        while not fatal_event.is_set() and not done_event.is_set():
            try:
                doc = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            await process_one_doc(
                doc, modality, out_path, target_count, client, sem, api_key, state, write_lock, fatal_event, done_event
            )

    n_workers = min(CONCURRENCY, len(work_docs), max(1, (target_count - unique_saved) * 2))
    await asyncio.gather(*(worker() for _ in range(n_workers)))

    elapsed = round(time.perf_counter() - state["t0"], 1)
    print(
        f"[{modality}] Finished: verified={state['verified_count']}/{target_count} (+{state['added']}, rej={state['rejected']}, {elapsed}s)",
        flush=True,
    )
    return state["verified_count"] >= target_count


async def run_async() -> int:
    api_key = load_gemini_key()
    fatal_event = asyncio.Event()
    limits = httpx.Limits(max_connections=40, max_keepalive_connections=40)
    async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
        ok_img = await craft_modality(client, api_key, "image", RAW_IMG, IMG_OUT, TARGET_IMAGE, fatal_event)
        if fatal_event.is_set():
            return 42
        ok_aud = await craft_modality(client, api_key, "audio", RAW_DIV_AUD, AUD_OUT, TARGET_AUDIO, fatal_event)
        if fatal_event.is_set():
            return 42
    return 0 if (ok_img and ok_aud) else 1


def main() -> None:
    rc = asyncio.run(run_async())
    sys.exit(rc)


if __name__ == "__main__":
    main()
