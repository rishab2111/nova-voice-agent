"""Document ingestion: text extraction and chunking."""

import io
import re
from pathlib import PurePath

SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".csv", ".json", ".py", ".html"}


def extract_text(filename: str, data: bytes) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type {ext!r}; supported: {', '.join(sorted(SUPPORTED))}")
    if ext == ".pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as e:  # pypdf raises many types on damaged or password-protected files
            raise ValueError("Couldn't read this PDF; it may be damaged or password-protected") from e
    text = data.decode("utf-8", errors="replace")
    if ext == ".html":
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
    return text


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Greedy paragraph packing up to `size` chars; long paragraphs are split on
    sentence boundaries; consecutive chunks share ~`overlap` chars of context."""
    text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for p in paras:
        if len(p) <= size:
            pieces.append(p)
        else:
            pieces.extend(_split_long(p, size))

    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + len(piece) + 2 > size:
            chunks.append(cur)
            tail = cur[-overlap:]
            cut = tail.find(" ")
            cur = (tail[cut + 1 :] if cut >= 0 else tail) + "\n\n" + piece
        else:
            cur = f"{cur}\n\n{piece}" if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


def _split_long(p: str, size: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", p)
    out: list[str] = []
    cur = ""
    for s in sentences:
        while len(s) > size:  # a single giant "sentence"
            out.append(s[:size])
            s = s[size:]
        if cur and len(cur) + len(s) + 1 > size:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        out.append(cur)
    return out
