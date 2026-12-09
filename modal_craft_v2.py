import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "v2_data" / "raw_pools"
V2_DIR = BASE_DIR / "v2_data"
SMOKE_DIR = V2_DIR / "modal_smoke"

IMG_OUT = V2_DIR / "crafted_image_650.jsonl"
AUD_OUT = V2_DIR / "crafted_audio_430.jsonl"
AUD_TAIL_OUT = V2_DIR / "crafted_audio_modal_tail.jsonl"
REJ_OUT = V2_DIR / "rejected.jsonl"
REJ_TAIL_OUT = V2_DIR / "rejected_modal_tail.jsonl"

TEACHER_MODEL = "Qwen/Qwen3-32B-FP8"
MAX_MODEL_LEN = 32768
GEN_MAX_TOKENS = 4096
VER_MAX_TOKENS = 1024
CHUNK_SIZE = 160

GEN_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "json_schema": {"type": "object"},
        "validated_output": {"type": "object"},
    },
    "required": ["question", "json_schema", "validated_output"],
    "additionalProperties": False,
}

VERIFIER_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "issues": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    },
    "required": ["verdict", "issues"],
    "additionalProperties": False,
}

GEN_SYSTEM = (
    "You are an expert dataset engineer crafting high-precision structured-extraction benchmark records "
    "(matching the Structured Output Benchmark / SOB format). "
    "Output ONLY a single valid JSON object with keys: \"question\", \"json_schema\", and \"validated_output\". "
    "Do not include commentary outside the JSON."
)

VER_SYSTEM = (
    "You are an independent strict data-quality auditor. "
    "Output ONLY a single valid JSON object with keys: \"verdict\" (\"PASS\" or \"FAIL\") and \"issues\" (array of short strings). "
    "If FAIL, list at most 3 concise issues (<= 25 words each)."
)

FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```", re.DOTALL)

craft_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "transformers", "huggingface_hub", "torch", "accelerate")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_file(str(BASE_DIR / "verify_crafted_record.py"), "/root/verify_crafted_record.py")
    .add_local_file(
        str(BASE_DIR / "v2_data" / "raw_pools" / "sob_leak_hashes.json"),
        "/root/v2_data/raw_pools/sob_leak_hashes.json",
    )
)

vol = modal.Volume.from_name("sob-hf-cache", create_if_missing=True)
app = modal.App("sob-craft-v2-35b-fp8")


def ctx_prefix_hash(text: str) -> str:
    return hashlib.sha256(text[:2000].encode("utf-8")).hexdigest()


def canonicalize_schema_strict(node: Any) -> Any:
    if isinstance(node, dict):
        if node.get("type") == "object" and isinstance(node.get("properties"), dict):
            node["properties"] = {k: canonicalize_schema_strict(v) for k, v in node["properties"].items()}
            node["required"] = list(node["properties"].keys())
            node["additionalProperties"] = False
        if node.get("type") == "array":
            node.pop("minItems", None)
            node.pop("maxItems", None)
        if isinstance(node.get("items"), dict):
            node["items"] = canonicalize_schema_strict(node["items"])
    return node


def align_nullable_schema(schema: Any, val: Any) -> None:
    if not isinstance(schema, dict):
        return
    if val is None:
        t = schema.get("type")
        if isinstance(t, str) and t != "null":
            schema["type"] = [t, "null"]
        elif isinstance(t, list) and "null" not in t:
            schema["type"] = list(t) + ["null"]
        if isinstance(schema.get("enum"), list) and None not in schema["enum"]:
            schema["enum"] = list(schema["enum"]) + [None]
        return
    if isinstance(val, dict) and isinstance(schema.get("properties"), dict):
        props = schema["properties"]
        for k, v in val.items():
            if k in props:
                align_nullable_schema(props[k], v)
    elif isinstance(val, list) and isinstance(schema.get("items"), dict):
        for item in val:
            align_nullable_schema(schema["items"], item)


def extract_json_obj(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    candidates = [raw_text.strip()]
    for m in FENCE_RE.findall(raw_text):
        candidates.append(m.strip())
    first = raw_text.find("{")
    last = raw_text.rfind("}")
    if first != -1 and last > first:
        candidates.append(raw_text[first : last + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def build_prompt_with_truncation(
    tokenizer: Any,
    system_prompt: str,
    build_user_fn: Any,
    context: str,
    max_prompt_tokens: int,
) -> Tuple[str, str, bool]:
    user_content = build_user_fn(context)
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    toks = tokenizer.encode(prompt, add_special_tokens=False)
    if len(toks) <= max_prompt_tokens:
        return prompt, context, False

    empty_user = build_user_fn("")
    empty_prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": empty_user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    overhead = len(tokenizer.encode(empty_prompt, add_special_tokens=False))
    budget = max(256, max_prompt_tokens - overhead - 64)

    ctx_toks = tokenizer.encode(context, add_special_tokens=False)
    if len(ctx_toks) <= budget:
        return prompt, context, False

    head_n = int(budget * 0.50)
    tail_n = budget - head_n
    marker = "\n\n...[TRANSCRIPT_TRUNCATED_FOR_CONTEXT_BUDGET]...\n\n"
    head_txt = tokenizer.decode(ctx_toks[:head_n], skip_special_tokens=True)
    tail_txt = tokenizer.decode(ctx_toks[-tail_n:], skip_special_tokens=True)
    trunc_ctx = head_txt + marker + tail_txt

    allowed_ctx = budget
    while True:
        user_content = build_user_fn(trunc_ctx)
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        final_len = len(tokenizer.encode(prompt, add_special_tokens=False))
        if final_len <= max_prompt_tokens or allowed_ctx <= 128:
            return prompt, trunc_ctx, True
        allowed_ctx = max(128, allowed_ctx - max(64, final_len - max_prompt_tokens + 32))
        head_n = int(allowed_ctx * 0.50)
        tail_n = allowed_ctx - head_n
        head_txt = tokenizer.decode(ctx_toks[:head_n], skip_special_tokens=True)
        tail_txt = tokenizer.decode(ctx_toks[-tail_n:], skip_special_tokens=True)
        trunc_ctx = head_txt + marker + tail_txt


def make_gen_user(
    doc: Dict[str, Any],
    modality: str,
    prior_obj: Optional[Dict[str, Any]] = None,
    errs: Optional[List[str]] = None,
) -> Any:
    tags = ", ".join(doc.get("stress_tags", []))

    def _build(ctx: str) -> str:
        mod_rule = (
            "target table rows/columns, nested findings, dates, percentages, and exact proper/accented names as written."
            if modality == "image"
            else "target decisions, speakers/roles, motions/votes, action items, numbers, and timelines spanning the BEGINNING, MIDDLE, and END of the transcript."
        )
        base = (
            f"Craft ONE SOB structured-extraction record from the document below.\n"
            f"Modality: {modality} | stress_tags: [{tags}]\n\n"
            "STRICT RULES:\n"
            f"1. `question`: Ask to extract multiple structured facts scattered across the document; {mod_rule}\n"
            "2. `json_schema`: Valid Draft-7 JSON Schema (`type: \"object\"`). EVERY `object` node MUST include `\"properties\"`, `\"required\"` (listing ALL its property keys), and `\"additionalProperties\": false`. Use unambiguous `snake_case` keys. Make it `hard` (depth >= 3 OR an array of nested objects), mixing `string`, `integer`/`number`, `boolean`, nullable (`[\"string\", \"null\"]`), and `enum`.\n"
            "3. `validated_output`: Strictly conforms to `json_schema`. Extract values verbatim from the context (exact spelling/diacritics, exact numbers/units, exact speaker tags). For arrays, be COMPLETE (no dropped tail items) and NON-REDUNDANT (zero duplicate objects or repeated strings). Keep `validated_output` <= 5,500 chars. Use `null` (with nullable schema) if a field is genuinely absent — NEVER fabricate dates/names, and do NOT invent derived count or summary-count fields unless that exact count appears verbatim in the document.\n\n"
            f"=== DOCUMENT ===\n{ctx}\n"
        )
        if prior_obj is not None and errs:
            base += (
                "\n=== PREVIOUS ATTEMPT FAILED VERIFICATION ===\n"
                f"Issues to fix: {' | '.join(errs)}\n"
                f"Previous JSON: {json.dumps(prior_obj, ensure_ascii=False)[:12000]}\n"
                "Return the corrected full JSON object {\"question\": ..., \"json_schema\": ..., \"validated_output\": ...}."
            )
        else:
            base += "\nReturn ONLY the JSON object {\"question\": ..., \"json_schema\": ..., \"validated_output\": ...}."
        return base

    return _build


def make_ver_user(question: str, schema_str: str, out_str: str) -> Any:
    def _build(ctx: str) -> str:
        return (
            "Audit this crafted structured-extraction record on 4 criteria:\n"
            "1. Factual Grounding: Are all extracted values supported by the context with zero hallucinated dates/names/numbers?\n"
            "2. Array Completeness: Did the ground truth include all clear items asked by the question (no dropped tail items or duplicates)?\n"
            "3. Exact Naming & Spelling: Do proper names, diacritics, numbers, and codes match the context verbatim?\n"
            "4. Schema-Question Alignment: Does `json_schema` cleanly match what `question` asks?\n\n"
            "IMPORTANT AUDITING RULES:\n"
            "- Listing nullable fields (`type: [\"string\", \"null\"]`) in `\"required\"` is standard valid Draft-7 JSON Schema — NEVER fail for that.\n"
            "- Judge grounding strictly against the provided CONTEXT verbatim — NEVER speculate that an OCR/ASR phrase in the context is a transcription error.\n"
            "- Do NOT fail over harmless stylistic schema design choices (e.g., splitting vs combining fields) when the question and schema are clear and values are factually grounded.\n"
            "- FAIL ONLY for real defects: hallucinated/wrong facts, numbers, dates, or speaker attributions; clearly missing requested items; wrong null/non-null; or clear schema-question mismatch.\n\n"
            f"=== CONTEXT ===\n{ctx}\n\n"
            f"=== QUESTION ===\n{question}\n\n"
            f"=== JSON SCHEMA ===\n{schema_str}\n\n"
            f"=== GROUND TRUTH ===\n{out_str}\n\n"
            "Return ONLY JSON: {\"verdict\": \"PASS\", \"issues\": []} if all 4 criteria pass cleanly, otherwise {\"verdict\": \"FAIL\", \"issues\": [\"...\"]}. "
            "If FAIL, list at most 3 concise issues (<= 25 words each)."
        )

    return _build


@app.cls(gpu="H100", image=craft_image, volumes={"/cache": vol}, timeout=3600)
class Crafter:
    @modal.enter()
    def load_model(self) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        import verify_crafted_record as vcr

        print(f"Loading {TEACHER_MODEL} on H100 (max_model_len={MAX_MODEL_LEN})...", flush=True)
        self.vcr = vcr
        self.tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL)
        llm_kwargs: Dict[str, Any] = {
            "model": TEACHER_MODEL,
            "dtype": "auto",
            "max_model_len": MAX_MODEL_LEN,
            "gpu_memory_utilization": 0.90,
            "enable_prefix_caching": True,
        }
        try:
            self.llm = LLM(**llm_kwargs)
        except TypeError:
            llm_kwargs.pop("enable_prefix_caching", None)
            self.llm = LLM(**llm_kwargs)

        gen_kwargs: Dict[str, Any] = {"temperature": 0.2, "top_p": 0.95, "max_tokens": GEN_MAX_TOKENS}
        ver_kwargs: Dict[str, Any] = {"temperature": 0.0, "max_tokens": VER_MAX_TOKENS}
        try:
            from vllm.sampling_params import StructuredOutputsParams

            gen_kwargs["structured_outputs"] = StructuredOutputsParams(json=GEN_JSON_SCHEMA)
            ver_kwargs["structured_outputs"] = StructuredOutputsParams(json=VERIFIER_JSON_SCHEMA)
        except Exception:
            pass
        self.gen_params = SamplingParams(**gen_kwargs)
        self.ver_params = SamplingParams(**ver_kwargs)
        self.max_gen_prompt = MAX_MODEL_LEN - GEN_MAX_TOKENS - 64
        self.max_ver_prompt = MAX_MODEL_LEN - VER_MAX_TOKENS - 64
        try:
            vol.commit()
        except Exception:
            pass

    @modal.method()
    def craft_chunk(self, modality: str, docs: List[Dict[str, Any]], target_n: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        verified: Dict[str, Dict[str, Any]] = {}
        cand_objs: Dict[str, Optional[Dict[str, Any]]] = {}
        effective_ctxs: Dict[str, str] = {}
        last_errors: Dict[str, List[str]] = {}
        round_stats: List[Dict[str, int]] = []

        doc_by_uid: Dict[str, Dict[str, Any]] = {}
        pending_uids: List[str] = []
        for d in docs:
            uid = f"{d['source_id']}__{ctx_prefix_hash(d['context'])[:8]}"
            if uid in doc_by_uid:
                continue
            doc_by_uid[uid] = d
            pending_uids.append(uid)

        for round_idx in range(3):
            if not pending_uids or len(verified) >= target_n:
                break

            prompts = []
            for uid in pending_uids:
                doc = doc_by_uid[uid]
                p, eff_ctx, _ = build_prompt_with_truncation(
                    self.tokenizer,
                    GEN_SYSTEM,
                    make_gen_user(
                        doc,
                        modality,
                        prior_obj=cand_objs.get(uid) if round_idx > 0 else None,
                        errs=last_errors.get(uid) if round_idx > 0 else None,
                    ),
                    doc["context"],
                    self.max_gen_prompt,
                )
                effective_ctxs[uid] = eff_ctx
                prompts.append(p)

            print(f"[{modality}] Round {round_idx}: Generating {len(prompts)} candidates...", flush=True)
            gen_outs = self.llm.generate(prompts, self.gen_params, use_tqdm=False)

            stage2_passed: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
            need_repair: Dict[str, List[str]] = {}

            for uid, out in zip(pending_uids, gen_outs):
                raw = out.outputs[0].text
                parsed = extract_json_obj(raw)
                if not parsed:
                    need_repair[uid] = ["[Stage1] Output was not a valid JSON object"]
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
                cand_objs[uid] = norm_cand

                ok2, errs2, meta2 = self.vcr.verify_record(
                    {
                        "record_id": uid,
                        "context": effective_ctxs[uid],
                        "question": q,
                        "json_schema": sc,
                        "validated_output": vo,
                    },
                    require_hard=True,
                    check_leakage=True,
                )
                if not ok2:
                    need_repair[uid] = [f"[Stage2] {e}" for e in errs2]
                else:
                    stage2_passed.append((uid, norm_cand, meta2))

            s3_pass = 0
            s3_fail = 0
            if stage2_passed:
                v_prompts = []
                for uid, cand, _ in stage2_passed:
                    vp, _, _ = build_prompt_with_truncation(
                        self.tokenizer,
                        VER_SYSTEM,
                        make_ver_user(
                            str(cand["question"]),
                            json.dumps(cand["json_schema"], ensure_ascii=False),
                            json.dumps(cand["validated_output"], ensure_ascii=False),
                        ),
                        effective_ctxs[uid],
                        self.max_ver_prompt,
                    )
                    v_prompts.append(vp)

                print(f"[{modality}] Round {round_idx}: Auditing {len(v_prompts)} Stage-2 passers...", flush=True)
                ver_outs = self.llm.generate(v_prompts, self.ver_params, use_tqdm=False)

                for (uid, cand, meta2), vout in zip(stage2_passed, ver_outs):
                    raw_ver_text = vout.outputs[0].text
                    vparsed = extract_json_obj(raw_ver_text) or {}
                    verdict = str(vparsed.get("verdict") or "FAIL").upper()
                    if verdict == "PASS":
                        s3_pass += 1
                        if len(verified) < target_n:
                            doc = doc_by_uid[uid]
                            ctx_hash = hashlib.sha256(effective_ctxs[uid].encode("utf-8")).hexdigest()
                            verified[uid] = {
                                "record_id": f"v2_{modality}_{ctx_hash[:16]}",
                                "source_id": uid,
                                "source_dataset": doc["source_dataset"],
                                "source_bucket": doc["source_bucket"],
                                "modality": modality,
                                "stress_tags": doc.get("stress_tags", []),
                                "schema_complexity": meta2["schema_complexity"],
                                "question_difficulty": "hard",
                                "context": effective_ctxs[uid],
                                "question": str(cand["question"]).strip(),
                                "json_schema": json.dumps(cand["json_schema"], ensure_ascii=False),
                                "validated_output": json.dumps(cand["validated_output"], ensure_ascii=False),
                                "repair_rounds": round_idx,
                                "crafted_by": "modal_qwen3_32b_fp8",
                                "meta": meta2,
                            }
                    else:
                        s3_fail += 1
                        if not vparsed:
                            issues = [f"Unparsed verifier output: {raw_ver_text.strip()[:240]}"]
                        else:
                            issues = vparsed.get("issues") or ["Failed Stage-3 audit"]
                        need_repair[uid] = [f"[Stage3] {iss}" for iss in issues[:4]]

            round_stats.append({
                "round": round_idx,
                "attempted": len(pending_uids),
                "stage2_passed": len(stage2_passed),
                "stage3_passed": s3_pass,
                "stage3_failed": s3_fail,
                "need_repair": len(need_repair),
            })
            print(f"[{modality}] Round {round_idx} summary: {round_stats[-1]} | total_verified={len(verified)}/{target_n}", flush=True)

            last_errors = need_repair
            pending_uids = [uid for uid in pending_uids if uid not in verified and uid in need_repair]

        rejected = [
            {
                "source_id": uid,
                "modality": modality,
                "source_bucket": doc_by_uid[uid].get("source_bucket"),
                "errors": last_errors.get(uid, ["Dropped after max repair rounds"]),
            }
            for uid in doc_by_uid
            if uid not in verified and uid in last_errors
        ]

        return {
            "wall_s": round(time.perf_counter() - t0, 1),
            "verified": list(verified.values()),
            "rejected": rejected,
            "round_stats": round_stats,
        }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]


def append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dedupe_pending(pool: List[Dict[str, Any]], done_hashes: set) -> List[Dict[str, Any]]:
    seen = set(done_hashes)
    out: List[Dict[str, Any]] = []
    for d in pool:
        h = ctx_prefix_hash(d["context"])
        if h in seen:
            continue
        seen.add(h)
        out.append(d)
    return out


@app.local_entrypoint()
def main(mode: str = "full") -> None:
    img_pool = load_jsonl(RAW_DIR / "raw_image_pool.jsonl")
    aud_pool = load_jsonl(RAW_DIR / "raw_audio_pool.jsonl")

    existing_img = load_jsonl(IMG_OUT)
    existing_aud = load_jsonl(AUD_OUT)
    done_img_hashes = {ctx_prefix_hash(r["context"]) for r in existing_img}
    done_aud_hashes = {ctx_prefix_hash(r["context"]) for r in existing_aud}

    pending_img = dedupe_pending(img_pool, done_img_hashes)
    pending_aud = dedupe_pending(aud_pool, done_aud_hashes)

    crafter = Crafter()

    if mode == "smoke":
        SMOKE_DIR.mkdir(parents=True, exist_ok=True)
        for mod, batch, target_n in [("image", pending_img[:5], 5), ("audio", pending_aud[:3], 3)]:
            data = crafter.craft_chunk.remote(mod, batch, target_n)
            (SMOKE_DIR / f"{mod}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in data["verified"]) + ("\n" if data["verified"] else ""),
                encoding="utf-8",
            )
            print(
                f"[SMOKE {mod}] verified={len(data['verified'])}/{target_n} "
                f"rejected={len(data['rejected'])} wall={data['wall_s']}s stats={data['round_stats']}"
            )
            if data["verified"]:
                s = data["verified"][0]
                print(f"  Sample Q: {s['question'][:160]}")
                print(f"  Sample OUT[:260]: {s['validated_output'][:260]}")
            for rej in data["rejected"]:
                print(f"  Sample reject: {rej}")
        return

    if mode == "audio_reverse":
        existing_tail = load_jsonl(AUD_TAIL_OUT)
        done_rev_hashes = set(done_aud_hashes) | {ctx_prefix_hash(r["context"]) for r in existing_tail}

        rejected_sids = set()
        if REJ_OUT.exists():
            for line in REJ_OUT.open("r", encoding="utf-8"):
                s = line.strip()
                if not s:
                    continue
                try:
                    rr = json.loads(s)
                except Exception:
                    continue
                if rr.get("modality") == "audio":
                    sid = str(rr.get("source_id") or "")
                    if sid:
                        rejected_sids.add(sid)
                        rejected_sids.add(sid.split("__", 1)[0])

        seen_pool = set(done_rev_hashes)
        untouched: List[Dict[str, Any]] = []
        retries: List[Dict[str, Any]] = []
        for d in aud_pool:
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
        rev_docs = work_docs[-200:][::-1]
        print(
            f"[AUDIO_REVERSE] existing_aud={len(existing_aud)}, existing_tail={len(existing_tail)}, "
            f"queue={len(work_docs)}, rev_batch={len(rev_docs)}",
            flush=True,
        )
        if not rev_docs:
            print("[AUDIO_REVERSE] No tail docs remaining.")
            return

        chunks = [c for c in (rev_docs[:100], rev_docs[100:200]) if c]
        total_tail = len(existing_tail)
        for idx, data in enumerate(
            crafter.craft_chunk.map(
                ["audio"] * len(chunks),
                chunks,
                [len(c) for c in chunks],
            ),
            start=1,
        ):
            append_jsonl(AUD_TAIL_OUT, data["verified"])
            append_jsonl(REJ_TAIL_OUT, data["rejected"])
            total_tail += len(data["verified"])
            print(
                f"[AUDIO_REVERSE map chunk {idx}/{len(chunks)}] +{len(data['verified'])} verified, "
                f"+{len(data['rejected'])} rejected in {data['wall_s']}s | tail_total={total_tail} | stats={data['round_stats']}",
                flush=True,
            )
        return

    if mode != "full":
        raise ValueError(f"Unsupported mode={mode!r}")

    total_img = len(existing_img)
    total_aud = len(existing_aud)
    need_img = max(0, 650 - total_img)
    need_aud = max(0, 430 - total_aud)
    print(
        f"Resuming full craft: existing image={total_img}/650 (need {need_img}, pending_pool={len(pending_img)}), "
        f"existing audio={total_aud}/430 (need {need_aud}, pending_pool={len(pending_aud)})"
    )

    for start in range(0, len(pending_img), CHUNK_SIZE):
        if need_img <= 0:
            break
        batch = pending_img[start : start + CHUNK_SIZE]
        data = crafter.craft_chunk.remote("image", batch, need_img)
        append_jsonl(IMG_OUT, data["verified"])
        append_jsonl(REJ_OUT, data["rejected"])
        got = len(data["verified"])
        need_img -= got
        total_img += got
        print(
            f"[FULL image chunk {start // CHUNK_SIZE + 1}] +{got} verified, +{len(data['rejected'])} rejected "
            f"in {data['wall_s']}s | total={total_img}/650 | stats={data['round_stats']}"
        )

    for start in range(0, len(pending_aud), CHUNK_SIZE):
        if need_aud <= 0:
            break
        batch = pending_aud[start : start + CHUNK_SIZE]
        data = crafter.craft_chunk.remote("audio", batch, need_aud)
        append_jsonl(AUD_OUT, data["verified"])
        append_jsonl(REJ_OUT, data["rejected"])
        got = len(data["verified"])
        need_aud -= got
        total_aud += got
        print(
            f"[FULL audio chunk {start // CHUNK_SIZE + 1}] +{got} verified, +{len(data['rejected'])} rejected "
            f"in {data['wall_s']}s | total={total_aud}/430 | stats={data['round_stats']}"
        )

    print(f"Full craft run finished: image={total_img}/650, audio={total_aud}/430")
