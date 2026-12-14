import re
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;…])\s*")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[，,、：:])\s*")


@dataclass
class TextChunk:
    text: str
    is_paragraph_end: bool = False


def split_script(
    text: str,
    max_chars: int = 90,
    first_chunk_max_chars: int | None = None,
) -> list[TextChunk]:
    """Split a Chinese/English script into natural chunks preserving paragraph breaks."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    chunks: list[TextChunk] = []

    for para in paragraphs:
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        para_chunks: list[str] = []
        buf = ""

        for sent in sentences:
            is_first = first_chunk_max_chars is not None and not chunks and not para_chunks
            limit = first_chunk_max_chars if is_first else max_chars

            if len(sent) > limit:
                if buf:
                    para_chunks.append(buf)
                    buf = ""
                    is_first = False
                para_chunks.extend(
                    _split_long_sentence(
                        sent,
                        max_chars,
                        first_max_chars=first_chunk_max_chars if is_first else None,
                    )
                )
                continue

            if buf and len(buf) + len(sent) > limit:
                para_chunks.append(buf)
                buf = sent
            else:
                buf = f"{buf}{sent}" if not buf or _is_cjk_join(buf, sent) else f"{buf} {sent}"

        if buf:
            para_chunks.append(buf)

        for idx, piece in enumerate(para_chunks):
            chunks.append(
                TextChunk(text=piece, is_paragraph_end=(idx == len(para_chunks) - 1))
            )

    return chunks


def _split_long_sentence(
    sentence: str, max_chars: int, first_max_chars: int | None = None
) -> list[str]:
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    result: list[str] = []
    buf = ""
    for clause in clauses:
        limit = first_max_chars if (first_max_chars is not None and not result) else max_chars
        if buf and len(buf) + len(clause) > limit:
            result.append(buf)
            buf = clause
        else:
            buf = f"{buf}{clause}" if not buf or _is_cjk_join(buf, clause) else f"{buf} {clause}"
    if buf:
        result.append(buf)
    return result


def _is_cjk_join(left: str, right: str) -> bool:
    return ord(left[-1]) > 127 or ord(right[0]) > 127
