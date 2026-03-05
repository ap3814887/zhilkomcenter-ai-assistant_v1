
import re
from typing import List


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_to_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть > 0")
    if overlap < 0:
        raise ValueError("overlap должен быть >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap должен быть < chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: List[str] = []
    step = chunk_size - overlap
    i = 0
    while i < len(text):
        chunk = text[i : i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        i += step
    return chunks
