"""Streaming sentence chunker.

Splits an LLM token stream into speakable chunks so TTS can start on the first
sentence while the model is still generating the rest. The very first chunk is
allowed to break early on a clause boundary (comma, dash, colon) to cut
time-to-first-audio further.
"""

import re

_SENTENCE_END = re.compile(r"([.!?…]+[\"')\]]*)(\s+)")
_CLAUSE_END = re.compile(r"([,;:—–])(\s+)")
_MARKDOWN = re.compile(r"(\*\*|__|`+|^#+\s*|^\s*[-*•]\s+)", re.MULTILINE)


def clean_for_speech(text: str) -> str:
    """Strip markdown and link syntax that sounds bad when read aloud."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"https?://\S+", "the link", text)
    text = _MARKDOWN.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SentenceChunker:
    def __init__(self, first_chunk_min_chars: int = 24, min_chars: int = 40, max_chars: int = 220):
        self._buf = ""
        self._emitted = 0
        self.first_chunk_min_chars = first_chunk_min_chars
        self.min_chars = min_chars
        self.max_chars = max_chars

    def feed(self, text: str) -> list[str]:
        """Add streamed text; return zero or more complete, speakable chunks."""
        self._buf += text
        out: list[str] = []
        while True:
            chunk = self._next_chunk()
            if chunk is None:
                break
            cleaned = clean_for_speech(chunk)
            if cleaned:
                out.append(cleaned)
                self._emitted += 1
        return out

    def flush(self) -> list[str]:
        rest = clean_for_speech(self._buf)
        self._buf = ""
        if rest:
            self._emitted += 1
            return [rest]
        return []

    def _next_chunk(self) -> str | None:
        first = self._emitted == 0
        min_len = self.first_chunk_min_chars if first else self.min_chars

        # Prefer sentence boundaries; accept short sentences on the first chunk
        for m in _SENTENCE_END.finditer(self._buf):
            end = m.end(1)
            if end >= min_len or first:
                return self._take(end, m.end())

        # First chunk: break on a clause boundary once we have enough text
        if first:
            for m in _CLAUSE_END.finditer(self._buf):
                if m.end(1) >= self.first_chunk_min_chars:
                    return self._take(m.end(1), m.end())

        # Very long run without punctuation: break at the last space
        if len(self._buf) > self.max_chars:
            cut = self._buf.rfind(" ", 0, self.max_chars)
            if cut > 0:
                return self._take(cut, cut + 1)
        return None

    def _take(self, end: int, resume: int) -> str:
        chunk, self._buf = self._buf[:end], self._buf[resume:]
        return chunk
