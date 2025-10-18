import json, re
from typing import Dict, Any, Optional
from model import run_ollama

SCHEMA = """{
  "document_type": "2-3 word label (e.g. 'customs form', 'invoice')",
  "contexts": ["up to 5 items, each 2-3 words"],
  "sensitive_items": ["any found pii (e.g. 'name','address','ssn','credit card')"]
}"""

SYS_RULES = """
Rules:
- Output ONLY one JSON object, no prose/markdown.
- All keys must exist; use empty string or [] if none.
- Lowercase; no punctuation except commas in arrays.
"""

def _build_primary_prompt(text: str, meta: Optional[Dict[str, Any]]) -> str:
    meta_str = ""
    if meta:
        meta_str = (
            f'Filename: {meta.get("filename")} | MIME: {meta.get("mime")} | '
            f'SizeBytes: {meta.get("size_bytes")} | CharsExtracted: {meta.get("chars_extracted")}\n'
        )
    return (
        "You are a JSON-only document classifier.\n"
        f"Schema:\n{SCHEMA}\n{SYS_RULES}\n"
        "Wrap the JSON between <json> and </json> tags.\n\n"
        f"Source metadata:\n{meta_str}\nText:\n{text}\n"
    )

def _build_repair_prompt(bad_output: str) -> str:
    # Convert whatever came back into the schema, strictly JSON.
    return (
        "Convert the following analysis into EXACTLY one JSON object using this schema:\n"
        f"{SCHEMA}\n{SYS_RULES}\n"
        "Return ONLY the JSON between <json> and </json>.\n\n"
        f"Analysis:\n{bad_output}\n"
    )

def _extract_json_block(s: str) -> Optional[str]:
    m = re.search(r"<json>(.*?)</json>", s, flags=re.DOTALL|re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # fallback: first {...} block
    m = re.search(r"\{.*?\}", s, flags=re.DOTALL)
    return m.group(0).strip() if m else None

def _parse_json(s: str) -> Optional[Dict[str, Any]]:
    if not s:
        return None
    # clean common junk
    s = re.sub(r"```.*?```", "", s, flags=re.DOTALL)
    s = re.sub(r",\s*}", "}", s)
    s = re.sub(r",\s*]", "]", s)
    try:
        return json.loads(s)
    except Exception:
        # last resort: truncate at last closing brace
        end = s.rfind("}")
        if end != -1:
            try:
                return json.loads(s[:end+1])
            except Exception:
                return None
        return None

def _valid_shape(d: Dict[str, Any]) -> bool:
    return isinstance(d, dict) and \
           "document_type" in d and "contexts" in d and "sensitive_items" in d

def analyze_document(text: str, model: str = "mistral:instruct",
                     source_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # 1) Primary attempt
    raw1 = run_ollama(_build_primary_prompt(text, source_meta), model=model)
    js1 = _parse_json(_extract_json_block(raw1))

    if not js1 or not _valid_shape(js1):
        # 2) Repair pass: force conversion to JSON
        raw2 = run_ollama(_build_repair_prompt(raw1), model=model)
        js2 = _parse_json(_extract_json_block(raw2))
        data = js2 if (js2 and _valid_shape(js2)) else {"raw_output": raw2 or raw1}
    else:
        data = js1

    # normalize: enforce types and caps
    if isinstance(data, dict) and "raw_output" not in data:
        dt = str(data.get("document_type", "")).strip().lower()
        ctx = [str(x).strip().lower() for x in (data.get("contexts") or [])][:5]
        sens = [str(x).strip().lower() for x in (data.get("sensitive_items") or [])]
        data = {"document_type": dt, "contexts": ctx, "sensitive_items": sens}

    return {"model": model, "source_meta": source_meta or {}, "analysis": data}
