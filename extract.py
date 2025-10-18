import os
import csv
import io
from typing import Tuple, Dict

# MIME/type detection (prefer python-magic; fallback to extension)
try:
    import magic  # requires libmagic; on Windows: install 'python-magic-bin'
    _HAS_MAGIC = True
except Exception:
    import mimetypes
    _HAS_MAGIC = False

# PDF
try:
    import fitz  # PyMuPDF
    _HAS_PYMUPDF = True
except Exception:
    _HAS_PYMUPDF = False

# DOCX
try:
    import docx
    _HAS_DOCX = True
except Exception:
    _HAS_DOCX = False

def _detect_mime(path: str) -> str:
    if _HAS_MAGIC:
        try:
            return magic.from_file(path, mime=True)
        except Exception:
            pass
    mime, _ = mimetypes.guess_type(path)
    return mime or "application/octet-stream"

def _read_pdf(path: str) -> str:
    if not _HAS_PYMUPDF:
        raise RuntimeError("PyMuPDF not installed: pip install pymupdf")
    doc = fitz.open(path)
    parts = []
    for page in doc:
        parts.append(page.get_text() or "")
    return "\n".join(parts)

def _read_docx(path: str) -> str:
    if not _HAS_DOCX:
        raise RuntimeError("python-docx not installed: pip install python-docx")
    d = docx.Document(path)
    return "\n".join(p.text for p in d.paragraphs)

def _read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def _read_csv(path: str) -> str:
    out = io.StringIO()
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        r = csv.reader(f)
        for row in r:
            out.write(", ".join(row) + "\n")
    return out.getvalue()

def extract_text(path: str) -> Tuple[str, Dict]:
    """
    Returns: (text, meta)
    meta includes: mime, size_bytes, filename
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    mime = _detect_mime(path)
    size = os.path.getsize(path)
    name = os.path.basename(path)

    if "pdf" in mime or path.lower().endswith(".pdf"):
        text = _read_pdf(path)
    elif "word" in mime or path.lower().endswith(".docx"):
        text = _read_docx(path)
    elif "csv" in mime or path.lower().endswith(".csv"):
        text = _read_csv(path)
    elif "text" in mime or path.lower().endswith((".txt", ".md", ".log")):
        text = _read_txt(path)
    else:
        # fallback: try reading as text
        try:
            text = _read_txt(path)
        except Exception:
            text = ""

    text = (text or "").replace("\r", "").strip()

    meta = {
        "filename": name,
        "mime": mime,
        "size_bytes": size,
        "chars_extracted": len(text),
    }
    return text, meta