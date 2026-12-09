import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from jsonschema import Draft7Validator
except Exception:
    Draft7Validator = None

BASE_DIR = Path(__file__).resolve().parent

NUM_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
PROPER_TOKEN_RE = re.compile(r"\b[A-Z\u00C0-\u024F][a-zA-Z\u00C0-\u024F0-9'-]{2,}\b")
STOP_CAPS = {
    "The", "This", "That", "These", "Those", "There", "Their", "They", "What", "When", "Where",
    "Which", "Who", "Whom", "Whose", "Why", "How", "Yes", "No", "True", "False", "Null", "None",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Not", "And", "But", "For", "With", "From", "Into",
    "During", "Including", "After", "Before", "Between", "Under", "Over", "Also", "However",
    "Unknown", "Other", "General", "Summary", "Total", "Section", "Table", "Figure", "Page",
    "Item", "Note", "Notes", "High", "Medium", "Low", "Approved", "Rejected", "Pending",
}

_LEAK_HASHES: Optional[Set[str]] = None
_TEST_IDS: Optional[Set[str]] = None


def norm_nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def text_hash(s: str) -> str:
    norm = " ".join(norm_nfc(s).split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_leakage_sets() -> Tuple[Set[str], Set[str]]:
    global _LEAK_HASHES, _TEST_IDS
    if _LEAK_HASHES is not None and _TEST_IDS is not None:
        return _LEAK_HASHES, _TEST_IDS

    precomp = BASE_DIR / "v2_data" / "raw_pools" / "sob_leak_hashes.json"
    if precomp.exists():
        data = json.loads(precomp.read_text(encoding="utf-8"))
        _LEAK_HASHES = set(data.get("hashes", []))
        _TEST_IDS = set(data.get("test_ids", []))
        return _LEAK_HASHES, _TEST_IDS

    import pyarrow.parquet as pq
    hashes: Set[str] = set()
    test_ids: Set[str] = set()
    manifest_p = BASE_DIR / "sft_data" / "test_663_manifest.json"
    if manifest_p.exists():
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        for r in m.get("records", []):
            test_ids.add(str(r["record_id"]))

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

    _LEAK_HASHES = hashes
    _TEST_IDS = test_ids
    return _LEAK_HASHES, _TEST_IDS


def flatten_leaf_paths(value: Any, prefix: str = "") -> Dict[str, Any]:
    leafs: Dict[str, Any] = {}
    if isinstance(value, dict):
        if not value and prefix:
            leafs[prefix] = {}
        else:
            for k, child in value.items():
                leafs.update(flatten_leaf_paths(child, f"{prefix}.{k}" if prefix else str(k)))
        return leafs
    if isinstance(value, list):
        if not value and prefix:
            leafs[prefix] = []
        else:
            for idx, child in enumerate(value):
                leafs.update(flatten_leaf_paths(child, f"{prefix}[{idx}]"))
        return leafs
    if prefix:
        leafs[prefix] = value
    return leafs


def inspect_schema_structure(schema: Dict[str, Any], depth: int = 1) -> Tuple[int, bool, List[str]]:
    max_depth = depth
    has_obj_array = False
    issues: List[str] = []

    if not isinstance(schema, dict):
        return max_depth, has_obj_array, ["Schema node is not a dict"]

    stype = schema.get("type")
    if isinstance(stype, list):
        non_null = [t for t in stype if t != "null"]
        stype = non_null[0] if len(non_null) == 1 else stype

    if stype == "object":
        props = schema.get("properties")
        if not isinstance(props, dict) or not props:
            issues.append(f"Object node at depth {depth} missing non-empty 'properties'")
        else:
            req = schema.get("required")
            if not isinstance(req, list) or set(req) != set(props.keys()):
                issues.append(f"Object node at depth {depth} 'required' must match all 'properties' keys")
            if schema.get("additionalProperties") is not False:
                issues.append(f"Object node at depth {depth} must set 'additionalProperties': false")
            for child in props.values():
                cd, coa, ci = inspect_schema_structure(child, depth + 1)
                max_depth = max(max_depth, cd)
                has_obj_array = has_obj_array or coa
                issues.extend(ci)
    elif stype == "array":
        items = schema.get("items")
        if not isinstance(items, dict):
            issues.append(f"Array node at depth {depth} missing 'items' schema")
        else:
            if items.get("type") == "object":
                has_obj_array = True
            cd, coa, ci = inspect_schema_structure(items, depth + 1)
            max_depth = max(max_depth, cd)
            has_obj_array = has_obj_array or coa
            issues.extend(ci)

    return max_depth, has_obj_array, issues


def classify_schema_complexity(schema: Dict[str, Any]) -> Tuple[str, int, bool, List[str]]:
    max_depth, has_obj_array, issues = inspect_schema_structure(schema, depth=1)
    # Note: top-level object with scalar props has max_depth=2.
    # Depth >= 3 (nested object inside object/array) or array of objects -> hard.
    complexity = "hard" if (has_obj_array or max_depth >= 3) else "medium"
    return complexity, max_depth, has_obj_array, issues


def check_anti_loop(obj: Any, path: str = "$") -> Optional[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            err = check_anti_loop(v, f"{path}.{k}")
            if err:
                return err
    elif isinstance(obj, list):
        if len(obj) >= 2 and all(isinstance(x, dict) for x in obj):
            seen = set()
            for x in obj:
                sig = json.dumps(x, sort_keys=True, ensure_ascii=False)
                if sig in seen:
                    return f"Duplicate object in array at {path}"
                seen.add(sig)
        elif len(obj) >= 3:
            placeholders = {"none", "n/a", "na", "null", "-", "--", "0", "0.0", "yes", "no", "true", "false"}
            counts: Dict[str, int] = {}
            for x in obj:
                if not isinstance(x, (dict, list)):
                    key = norm_nfc(str(x).strip()).lower()
                    counts[key] = counts.get(key, 0) + 1
                    c = counts[key]
                    if len(key) >= 20 and c >= 3:
                        return f"Repeated scalar item ({key!r} x{c}) in array at {path}"
                    if c >= 12 or (len(key) < 20 and key not in placeholders and c >= 6):
                        return f"Repeated scalar item ({key!r} x{c}) in array at {path}"
        for idx, x in enumerate(obj):
            err = check_anti_loop(x, f"{path}[{idx}]")
            if err:
                return err
    return None


_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _under_100(n: int) -> List[str]:
    if n < 20:
        return [_ONES[n]]
    t, o = divmod(n, 10)
    return [_TENS[t]] if o == 0 else [f"{_TENS[t]} {_ONES[o]}"]


def _under_1000(n: int) -> List[str]:
    if n < 100:
        return _under_100(n)
    h, r = divmod(n, 100)
    prefixes = [f"{_ONES[h]} hundred"]
    if h == 1:
        prefixes.append("a hundred")
    if r == 0:
        return prefixes
    out: List[str] = []
    for p in prefixes:
        for tail in _under_100(r):
            out.append(f"{p} {tail}")
            out.append(f"{p} and {tail}")
    return out


def int_to_word_variants(n: int) -> List[str]:
    if n < 0 or n > 999999:
        return []
    if n < 1000:
        return list(dict.fromkeys(_under_1000(n)))
    k, r = divmod(n, 1000)
    k_prefixes = [f"{kp} thousand" for kp in _under_1000(k)]
    if r == 0:
        return list(dict.fromkeys(k_prefixes))
    out: List[str] = []
    for kp in k_prefixes:
        for tail in _under_1000(r):
            out.append(f"{kp} {tail}")
            if r < 100:
                out.append(f"{kp} and {tail}")
    return list(dict.fromkeys(out))


def decimal_to_word_variants(token: str) -> List[str]:
    if not re.fullmatch(r"\d+\.\d+", token):
        return []
    whole_s, frac_s = token.split(".", 1)
    if len(frac_s) > 4:
        return []
    whole_val = int(whole_s)
    if whole_val < 0 or whole_val > 999999:
        return []
    whole_variants = int_to_word_variants(whole_val)
    if not whole_variants:
        return []

    # Digit-by-digit fractional words (allowing 'oh'/'o' for '0')
    frac_parts: List[List[str]] = []
    for ch in frac_s:
        if ch == "0":
            frac_parts.append(["zero", "oh", "o"])
        else:
            frac_parts.append([_ONES[int(ch)]])
    frac_variants: List[str] = [""]
    for opts in frac_parts:
        frac_variants = [f"{prev} {opt}".strip() for prev in frac_variants for opt in opts]
    if len(frac_s) == 2:
        frac_variants.extend(int_to_word_variants(int(frac_s)))
    frac_variants = list(dict.fromkeys(frac_variants))

    out: List[str] = []
    for w in whole_variants:
        for f in frac_variants:
            out.append(f"{w} point {f}")

    trimmed = frac_s.rstrip("0")
    if trimmed == "5":
        for w in whole_variants:
            out.append(f"{w} and a half")
        if whole_val == 0:
            out.extend(["half", "a half"])
    elif trimmed == "25":
        for w in whole_variants:
            out.append(f"{w} and a quarter")
    elif trimmed == "75":
        for w in whole_variants:
            out.append(f"{w} and three quarters")
    return list(dict.fromkeys(out))


def check_grounding(context: str, output_obj: Any) -> Tuple[bool, Dict[str, Any]]:
    ctx_nfc = norm_nfc(context)
    ctx_low = ctx_nfc.lower()
    ctx_compact = re.sub(r"[,_\s]+", "", ctx_low)
    ctx_words = re.sub(r"[-–—]", " ", ctx_low)

    leaves = flatten_leaf_paths(output_obj)
    num_tokens: List[str] = []
    prop_tokens: List[str] = []

    for path, val in leaves.items():
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)):
            is_int = isinstance(val, int) or val.is_integer()
            if is_int and 0 <= int(val) <= 50:
                last_key = path.rsplit(".", 1)[-1].split("[", 1)[0].lower()
                if any(k in last_key for k in ("count", "total", "num_", "number_of", "index", "rank", "order")):
                    continue
            s = str(int(val)) if isinstance(val, float) and val.is_integer() else str(val)
            if len(re.sub(r"\D", "", s)) >= 2:
                num_tokens.append(s)
        elif isinstance(val, str):
            s = norm_nfc(val.strip())
            if not s:
                continue
            for m in NUM_TOKEN_RE.findall(s):
                if len(re.sub(r"\D", "", m)) >= 2:
                    num_tokens.append(m)
            for m in PROPER_TOKEN_RE.findall(s):
                if m not in STOP_CAPS:
                    prop_tokens.append(m)

    num_hits = 0
    num_misses: List[str] = []
    year_misses: List[str] = []
    for nt in num_tokens:
        nt_low = nt.lower()
        nt_compact = re.sub(r"[,_\s]+", "", nt_low)
        matched = (nt_low in ctx_low) or (nt_compact in ctx_compact)
        if not matched and re.fullmatch(r"\d+", nt):
            n_val = int(nt)
            if 0 <= n_val <= 999999:
                for phrase in int_to_word_variants(n_val):
                    if re.search(rf"\b{re.escape(phrase)}\b", ctx_words):
                        matched = True
                        break
        if not matched and re.fullmatch(r"\d+\.\d+", nt):
            for phrase in decimal_to_word_variants(nt):
                if re.search(rf"\b{re.escape(phrase)}\b", ctx_words):
                    matched = True
                    break
        if matched:
            num_hits += 1
        else:
            num_misses.append(nt)
            for y in re.findall(r"(?:19|20)\d{2}", nt):
                if y not in ctx_low:
                    year_misses.append(y)

    prop_hits = 0
    prop_misses: List[str] = []
    for pt in prop_tokens:
        pt_low = pt.lower()
        if pt_low in ctx_low:
            prop_hits += 1
        else:
            prop_misses.append(pt)

    num_ratio = (num_hits / len(num_tokens)) if num_tokens else 1.0
    prop_ratio = (prop_hits / len(prop_tokens)) if prop_tokens else 1.0
    num_ok = (len(year_misses) == 0) and (
        num_ratio >= 0.85 or (2 <= len(num_tokens) <= 3 and len(num_misses) <= 1)
    )
    prop_ok = (prop_ratio >= 0.80) or (len(prop_tokens) <= 3 and len(prop_misses) <= 1)
    ok = num_ok and prop_ok
    return ok, {
        "num_total": len(num_tokens),
        "num_hits": num_hits,
        "num_ratio": round(num_ratio, 3),
        "num_misses": num_misses[:5],
        "prop_total": len(prop_tokens),
        "prop_hits": prop_hits,
        "prop_ratio": round(prop_ratio, 3),
        "prop_misses": prop_misses[:5],
    }


def _matches_type(val: Any, expected: str) -> bool:
    if expected == "null":
        return val is None
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "string":
        return isinstance(val, str)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    return True


def stdlib_validate_instance(instance: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    errs: List[str] = []
    if not isinstance(schema, dict):
        return [f"{path}: schema node must be object"]

    if "enum" in schema and isinstance(schema["enum"], list):
        if instance not in schema["enum"]:
            errs.append(f"{path}: value {instance!r} not in enum {schema['enum']}")

    stype = schema.get("type")
    if stype is not None:
        allowed = stype if isinstance(stype, list) else [stype]
        if not any(_matches_type(instance, t) for t in allowed):
            errs.append(f"{path}: expected type {stype}, got {type(instance).__name__}")
            return errs

    if isinstance(instance, dict):
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for rkey in req:
            if rkey not in instance:
                errs.append(f"{path}: missing required key {rkey!r}")
        if schema.get("additionalProperties") is False:
            extra = set(instance.keys()) - set(props.keys())
            if extra:
                errs.append(f"{path}: unexpected extra keys {sorted(extra)}")
        for k, v in instance.items():
            if k in props and isinstance(props[k], dict):
                errs.extend(stdlib_validate_instance(v, props[k], f"{path}.{k}"))
    elif isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errs.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errs.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        items_sc = schema.get("items")
        if isinstance(items_sc, dict):
            for idx, item in enumerate(instance):
                errs.extend(stdlib_validate_instance(item, items_sc, f"{path}[{idx}]"))
    return errs


def verify_record(
    record: Dict[str, Any],
    require_hard: bool = False,
    check_leakage: bool = True,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    errors: List[str] = []
    meta: Dict[str, Any] = {}

    context = str(record.get("context") or "")
    question = str(record.get("question") or "").strip()
    if len(question) < 15:
        errors.append("Question is missing or too short (<15 chars)")

    # 1. Parse json_schema and validated_output
    raw_schema = record.get("json_schema")
    raw_out = record.get("validated_output")
    try:
        schema = json.loads(raw_schema) if isinstance(raw_schema, str) else raw_schema
    except Exception as e:
        return False, [f"Invalid json_schema JSON: {e}"], meta
    try:
        output_obj = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
    except Exception as e:
        return False, [f"Invalid validated_output JSON: {e}"], meta

    if not isinstance(schema, dict) or schema.get("type") != "object":
        errors.append("Root json_schema must be a JSON object with type='object'")
    if not isinstance(output_obj, dict):
        errors.append("Root validated_output must be a JSON object")

    if errors:
        return False, errors, meta

    # 2. Draft-7 schema + instance validation
    if Draft7Validator is not None:
        try:
            Draft7Validator.check_schema(schema)
        except Exception as e:
            errors.append(f"Invalid Draft-7 schema: {e}")

        if not errors:
            try:
                Draft7Validator(schema).validate(output_obj)
            except Exception as e:
                errors.append(f"validated_output fails Draft-7 schema validation: {e.message if hasattr(e, 'message') else e}")
    else:
        std_errs = stdlib_validate_instance(output_obj, schema)
        if std_errs:
            errors.extend(std_errs[:4])

    # 3. Complexity & strictness check
    complexity, max_depth, has_obj_array, struct_issues = classify_schema_complexity(schema)
    meta["schema_complexity"] = complexity
    meta["max_depth"] = max_depth
    meta["has_obj_array"] = has_obj_array
    if struct_issues:
        errors.extend(struct_issues[:4])
    if require_hard and complexity != "hard":
        errors.append(f"Expected 'hard' schema complexity, got '{complexity}' (depth={max_depth}, obj_array={has_obj_array})")

    # 4. Anti-loop / duplicate array guard
    loop_err = check_anti_loop(output_obj)
    if loop_err:
        errors.append(loop_err)

    # 5. Length & density budget
    leaves = flatten_leaf_paths(output_obj)
    out_str = json.dumps(output_obj, ensure_ascii=False)
    meta["leaf_count"] = len(leaves)
    meta["output_chars"] = len(out_str)
    if len(leaves) < 3:
        errors.append(f"Too few leaves ({len(leaves)} < 3)")
    if len(out_str) > 6500:
        errors.append(f"validated_output too long ({len(out_str)} > 6500 chars)")

    # 6. Deterministic grounding ratio
    g_ok, g_meta = check_grounding(context, output_obj)
    meta["grounding"] = g_meta
    if not g_ok:
        errors.append(
            f"Grounding check failed: num={g_meta['num_hits']}/{g_meta['num_total']} ({g_meta['num_ratio']}, misses={g_meta['num_misses']}), "
            f"prop={g_meta['prop_hits']}/{g_meta['prop_total']} ({g_meta['prop_ratio']}, misses={g_meta['prop_misses']})"
        )

    # 7. Zero leakage check
    if check_leakage:
        leak_hashes, test_ids = load_leakage_sets()
        if str(record.get("record_id") or "") in test_ids:
            errors.append("Leakage: record_id collides with test_663")
        if text_hash(context) in leak_hashes:
            errors.append("Leakage: context SHA-256 collides with existing SOB parquet")

    return len(errors) == 0, errors, meta


def run_self_test() -> None:
    ctx = (
        "City Council Meeting on 2023-05-14 in Malmö, Sweden. "
        "Councilmember Astrid Lindqvist presented Budget Motion 42-B for 1,250,000 SEK. "
        "Councilmember José García seconded. Motion passed 9 to 2."
    )
    good_schema = {
        "type": "object",
        "properties": {
            "meeting_city": {"type": "string"},
            "meeting_date": {"type": "string"},
            "motions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "motion_id": {"type": "string"},
                        "presenter": {"type": "string"},
                        "seconder": {"type": "string"},
                        "amount_sek": {"type": "integer"},
                    },
                    "required": ["motion_id", "presenter", "seconder", "amount_sek"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["meeting_city", "meeting_date", "motions"],
        "additionalProperties": False,
    }
    good_out = {
        "meeting_city": "Malmö",
        "meeting_date": "2023-05-14",
        "motions": [
            {
                "motion_id": "42-B",
                "presenter": "Astrid Lindqvist",
                "seconder": "José García",
                "amount_sek": 1250000,
            }
        ],
    }

    ok, errs, meta = verify_record(
        {
            "question": "Extract the meeting city, date, and full details of all budget motions presented.",
            "context": ctx,
            "json_schema": json.dumps(good_schema),
            "validated_output": json.dumps(good_out),
        },
        require_hard=True,
        check_leakage=False,
    )
    assert ok and meta["schema_complexity"] == "hard", f"Good record failed: {errs}"

    # Bad grounding (hallucinated date & misspelled name)
    bad_ground = json.loads(json.dumps(good_out))
    bad_ground["meeting_date"] = "2024-03-11"
    bad_ground["motions"][0]["seconder"] = "Jose Grcia"
    ok2, errs2, _ = verify_record(
        {
            "question": "Extract the meeting city, date, and full details of all budget motions presented.",
            "context": ctx,
            "json_schema": json.dumps(good_schema),
            "validated_output": json.dumps(bad_ground),
        },
        require_hard=True,
        check_leakage=False,
    )
    assert not ok2 and any("Grounding" in e for e in errs2), f"Expected grounding error, got {errs2}"

    # Duplicate array item (anti-loop)
    bad_dup = json.loads(json.dumps(good_out))
    bad_dup["motions"].append(bad_dup["motions"][0])
    ok3, errs3, _ = verify_record(
        {
            "question": "Extract the meeting city, date, and full details of all budget motions presented.",
            "context": ctx,
            "json_schema": json.dumps(good_schema),
            "validated_output": json.dumps(bad_dup),
        },
        require_hard=True,
        check_leakage=False,
    )
    assert not ok3 and any("Duplicate" in e for e in errs3), f"Expected duplicate error, got {errs3}"

    # Draft-7 failure (missing required key)
    bad_schema_out = {"meeting_city": "Malmö", "motions": good_out["motions"]}
    ok4, errs4, _ = verify_record(
        {
            "question": "Extract the meeting city, date, and full details of all budget motions presented.",
            "context": ctx,
            "json_schema": json.dumps(good_schema),
            "validated_output": json.dumps(bad_schema_out),
        },
        require_hard=True,
        check_leakage=False,
    )
    assert not ok4, "Expected Draft-7 failure"

    # Derived count <= 50 on count key should pass grounding
    derived_schema = json.loads(json.dumps(good_schema))
    derived_schema["properties"]["total_motions"] = {"type": "integer"}
    derived_schema["required"].append("total_motions")
    derived_out = json.loads(json.dumps(good_out))
    derived_out["total_motions"] = 10
    ok5, errs5, _ = verify_record(
        {
            "question": "Extract the meeting city, date, total_motions, and full details of all budget motions presented.",
            "context": ctx,
            "json_schema": json.dumps(derived_schema),
            "validated_output": json.dumps(derived_out),
        },
        require_hard=True,
        check_leakage=False,
    )
    assert ok5, f"Derived count record failed: {errs5}"

    # Short placeholder scalar repeats pass anti-loop; spoken English numbers ground integers
    assert check_anti_loop({"vals": ["none", "none", "none"]}) is None, "Placeholder scalar repeat should pass"
    spoken_ctx = "The committee approved one hundred and forty units and twenty amendments."
    g_ok, g_meta = check_grounding(spoken_ctx, {"units": 140, "amendments": 20})
    assert g_ok and g_meta["num_hits"] == 2, f"Spoken number grounding failed: {g_meta}"

    # Spoken decimals and fractions ground decimal leaves while unmentioned 99.9 fails
    dec_ctx = (
        "Phase one lasted twelve and a half months at fifteen point five percent interest, "
        "yielding eight point two million across fifty-three point six six hectares."
    )
    g_dec_ok, g_dec_meta = check_grounding(
        dec_ctx, {"months": 12.5, "rate": 15.5, "yield_m": 8.2, "area_ha": 53.66}
    )
    assert g_dec_ok and g_dec_meta["num_hits"] == 4, f"Spoken decimal grounding failed: {g_dec_meta}"
    g_dec_bad, g_dec_bad_meta = check_grounding(dec_ctx, {"bogus": 99.9})
    assert not g_dec_bad, f"Unmentioned 99.9 should fail grounding: {g_dec_bad_meta}"
    print("All verify_crafted_record.py self-tests PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
