import asyncio
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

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
RAW_AUD = BASE_DIR / "v2_data" / "raw_pools" / "raw_audio_pool.jsonl"
AUD_OUT = BASE_DIR / "v2_data" / "crafted_audio_430.jsonl"
REJ_OUT = BASE_DIR / "v2_data" / "rejected.jsonl"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_ID = "qwen/qwen3-32b"
TARGET_AUDIO = 430
CONCURRENCY = 50
MAX_CONTEXT_CHARS = 96000
TRUNC_MARKER = "\n\n...[TRANSCRIPT_TRUNCATED_FOR_CONTEXT_BUDGET]...\n\n"


class OutOfCreditsError(Exception):
    pass


def load_api_key() -> str:
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "OPENROUTER_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    val = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if val:
        return val
    raise RuntimeError("OPENROUTER_API_KEY not found in .env or environment")


def truncate_context_chars(context: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    if len(context) <= max_chars:
        return context
    half = (max_chars - len(TRUNC_MARKER)) // 2
    return context[:half] + TRUNC_MARKER + context[-half:]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]


async def call_openrouter(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    top_p: Optional[float] = None,
    credits_event: asyncio.Event,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://local.sob-craft-v2",
        "X-Title": "sob-craft-v2-audio",
    }
    base_payload: Dict[str, Any] = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": {"enabled": False},
        "response_format": {"type": "json_object"},
        "provider": {"sort": "throughput", "max_price": {"prompt": 0.15, "completion": 0.40}},
    }
    if top_p is not None:
        base_payload["top_p"] = top_p

    use_json_format = True
    use_provider_filter = True
    for attempt in range(5):
        if credits_event.is_set():
            raise OutOfCreditsError("Out of credits")

        payload = dict(base_payload)
        if not use_json_format:
            payload.pop("response_format", None)
        if not use_provider_filter:
            payload.pop("provider", None)

        async with sem:
            if credits_event.is_set():
                raise OutOfCreditsError("Out of credits")
            try:
                resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == 4:
                    raise RuntimeError(f"Network error: {exc}") from exc
                await asyncio.sleep((2 ** attempt) + random.uniform(0.2, 0.9))
                continue

        if resp.status_code == 402:
            credits_event.set()
            raise OutOfCreditsError(f"HTTP 402: {resp.text[:240]}")

        body_low = resp.text.lower()
        if any(tok in body_low for tok in ("insufficient credits", "more credits", "can only afford")):
            credits_event.set()
            raise OutOfCreditsError(f"Credits exhausted ({resp.status_code}): {resp.text[:240]}")

        if use_provider_filter and (
            resp.status_code == 404
            or (resp.status_code == 400 and ("provider" in body_low or "no endpoints" in body_low))
        ):
            use_provider_filter = False
            continue

        if resp.status_code == 400 and use_json_format and ("response_format" in body_low or "json_object" in body_low):
            use_json_format = False
            continue

        if resp.status_code in (429, 500, 502, 503, 504):
            if attempt == 4:
                raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:240]}")
            await asyncio.sleep((2 ** attempt) + random.uniform(0.3, 1.1))
            continue

        if resp.status_code >= 400:
            raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        if "error" in data and data["error"]:
            err_msg = json.dumps(data["error"]).lower()
            if data["error"].get("code") == 402 or any(
                tok in err_msg for tok in ("insufficient", "credits", "afford")
            ):
                credits_event.set()
                raise OutOfCreditsError(f"API error 402: {err_msg[:240]}")
            if use_provider_filter and (
                data["error"].get("code") == 404
                or "no allowed providers" in err_msg
                or "no endpoints" in err_msg
            ):
                use_provider_filter = False
                continue
            raise RuntimeError(f"API error: {err_msg[:240]}")

        choices = data.get("choices") or []
        if not choices:
            if attempt == 4:
                raise RuntimeError("Empty choices in OpenRouter response")
            await asyncio.sleep((2 ** attempt) + 0.5)
            continue
        content = choices[0].get("message", {}).get("content") or ""
        return str(content)

    raise RuntimeError("Exhausted retries")


async def process_one_doc(
    doc: Dict[str, Any],
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    api_key: str,
    state: Dict[str, Any],
    write_lock: asyncio.Lock,
    credits_event: asyncio.Event,
    done_event: asyncio.Event,
) -> None:
    eff_ctx = truncate_context_chars(doc["context"])
    pref_hash = ctx_prefix_hash(eff_ctx)
    uid = f"{doc['source_id']}__{pref_hash[:8]}"

    prior_obj: Optional[Dict[str, Any]] = None
    last_errors: List[str] = []

    for round_idx in range(3):
        if credits_event.is_set() or done_event.is_set():
            return

        gen_user = make_gen_user(
            doc,
            "audio",
            prior_obj=prior_obj if round_idx > 0 else None,
            errs=last_errors if round_idx > 0 else None,
        )(eff_ctx)
        try:
            raw_gen = await call_openrouter(
                client,
                sem,
                api_key,
                GEN_SYSTEM,
                gen_user,
                temperature=0.2,
                top_p=0.95,
                max_tokens=4096,
                credits_event=credits_event,
            )
        except OutOfCreditsError:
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
        if not ok2:
            last_errors = [f"[Stage2] {e}" for e in errs2]
            continue

        if credits_event.is_set() or done_event.is_set():
            return

        ver_user = make_ver_user(
            str(q),
            json.dumps(sc, ensure_ascii=False),
            json.dumps(vo, ensure_ascii=False),
        )(eff_ctx)
        try:
            raw_ver = await call_openrouter(
                client,
                sem,
                api_key,
                VER_SYSTEM,
                ver_user,
                temperature=0.0,
                max_tokens=1024,
                credits_event=credits_event,
            )
        except OutOfCreditsError:
            return
        except Exception as exc:
            last_errors = [f"[Stage3] API/ver failure: {str(exc)[:180]}"]
            continue

        vparsed = extract_json_obj(raw_ver) or {}
        verdict = str(vparsed.get("verdict") or "FAIL").upper()
        if verdict == "PASS":
            ctx_hash = hashlib.sha256(eff_ctx.encode("utf-8")).hexdigest()
            rec = {
                "record_id": f"v2_audio_{ctx_hash[:16]}",
                "source_id": uid,
                "source_dataset": doc["source_dataset"],
                "source_bucket": doc["source_bucket"],
                "modality": "audio",
                "stress_tags": doc.get("stress_tags", []),
                "schema_complexity": meta2["schema_complexity"],
                "question_difficulty": "hard",
                "context": eff_ctx,
                "question": str(q).strip(),
                "json_schema": json.dumps(sc, ensure_ascii=False),
                "validated_output": json.dumps(vo, ensure_ascii=False),
                "repair_rounds": round_idx,
                "crafted_by": "openrouter_qwen3_32b",
                "meta": meta2,
            }
            async with write_lock:
                if pref_hash in state["done_hashes"] or state["verified_count"] >= TARGET_AUDIO:
                    done_event.set()
                    return
                with AUD_OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                state["done_hashes"].add(pref_hash)
                state["verified_count"] += 1
                state["added"] += 1
                vc = state["verified_count"]
                if vc >= TARGET_AUDIO:
                    done_event.set()
                if state["added"] % 10 == 0 or vc >= TARGET_AUDIO:
                    elapsed = round(time.perf_counter() - state["t0"], 1)
                    print(
                        f"[OPENROUTER] saved {vc}/{TARGET_AUDIO} (+{state['added']}, rej={state['rejected']}) in {elapsed}s",
                        flush=True,
                    )
            return

        if not vparsed:
            issues = [f"Unparsed verifier output: {raw_ver.strip()[:240]}"]
        else:
            issues = vparsed.get("issues") or ["Failed Stage-3 audit"]
        last_errors = [f"[Stage3] {iss}" for iss in issues[:4]]

    if credits_event.is_set() or done_event.is_set():
        return

    rej = {
        "source_id": uid,
        "modality": "audio",
        "source_bucket": doc.get("source_bucket"),
        "errors": last_errors or ["Dropped after max repair rounds"],
    }
    async with write_lock:
        with REJ_OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rej, ensure_ascii=False) + "\n")
            f.flush()
        state["rejected"] += 1


async def run_async() -> int:
    api_key = load_api_key()
    existing_aud = load_jsonl(AUD_OUT)
    done_hashes: Set[str] = {ctx_prefix_hash(r["context"]) for r in existing_aud}
    unique_saved = len(done_hashes)
    if unique_saved >= TARGET_AUDIO:
        print(f"Already at {unique_saved}/{TARGET_AUDIO} unique verified audio rows.")
        return 0

    rej_rows = load_jsonl(REJ_OUT)
    rejected_sids: Set[str] = set()
    for r in rej_rows:
        if r.get("modality") == "audio":
            sid = str(r.get("source_id") or "")
            if sid:
                rejected_sids.add(sid)
                rejected_sids.add(sid.split("__", 1)[0])

    raw_pool = load_jsonl(RAW_AUD)
    seen_pool: Set[str] = set(done_hashes)
    untouched: List[Dict[str, Any]] = []
    retries: List[Dict[str, Any]] = []
    for d in raw_pool:
        h = ctx_prefix_hash(d["context"])
        if h in seen_pool:
            continue
        seen_pool.add(h)
        sid = str(d.get("source_id") or "")
        uid = f"{sid}__{h[:8]}"
        if sid in rejected_sids or uid in rejected_sids:
            retries.append(d)
        else:
            untouched.append(d)

    work_docs = untouched + retries
    print(
        f"Starting OpenRouter audio craft: existing={unique_saved}/{TARGET_AUDIO}, "
        f"untouched_pool={len(untouched)}, retry_pool={len(retries)}, total_queue={len(work_docs)}",
        flush=True,
    )
    if not work_docs:
        print("No pending audio docs in raw_audio_pool.jsonl.")
        return 0

    queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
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
    credits_event = asyncio.Event()
    done_event = asyncio.Event()

    async with httpx.AsyncClient(
        timeout=120.0,
        limits=httpx.Limits(max_connections=60, max_keepalive_connections=60),
    ) as client:
        async def worker() -> None:
            while not credits_event.is_set() and not done_event.is_set():
                try:
                    doc = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                if doc is None:
                    return
                await process_one_doc(
                    doc, client, sem, api_key, state, write_lock, credits_event, done_event
                )

        n_workers = min(CONCURRENCY, len(work_docs))
        await asyncio.gather(*(worker() for _ in range(n_workers)))

    elapsed = round(time.perf_counter() - state["t0"], 1)
    print(
        f"OpenRouter run finished: verified={state['verified_count']}/{TARGET_AUDIO} "
        f"(+{state['added']}, rej={state['rejected']}, elapsed={elapsed}s, out_of_credits={credits_event.is_set()})",
        flush=True,
    )
    if credits_event.is_set() and state["verified_count"] < TARGET_AUDIO:
        return 42
    return 0


def main() -> None:
    rc = asyncio.run(run_async())
    sys.exit(rc)


if __name__ == "__main__":
    main()
