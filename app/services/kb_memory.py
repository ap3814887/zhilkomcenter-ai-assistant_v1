from __future__ import annotations

import re
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.core.config import settings
from app.utils.md_parser import parse_md_to_qa


@dataclass(frozen=True)
class KBDirectAnswer:
    question: str
    answer: str
    doc: str
    score: float = 1.0


def normalize_question(text: str) -> str:
    text = (text or "").lower().replace("ё", "е")
    return re.sub(r"[^0-9a-zа-я]+", " ", text).strip()


@lru_cache(maxsize=256)
def _read_markdown(path: Path, signature: tuple[int, ...]) -> str:
    return path.read_text(encoding="utf-8")


Documents = tuple[tuple[str, str], ...]
_request_documents: ContextVar[Documents | None] = ContextVar("request_documents", default=None)


@contextmanager
def document_snapshot(documents=None):
    documents = read_documents() if documents is None else documents
    token = _request_documents.set(documents)
    try:
        yield documents
    finally:
        _request_documents.reset(token)


def read_documents() -> Documents:
    snapshot = _request_documents.get()
    if snapshot is not None:
        return snapshot
    root = Path(settings.kb_path)
    files = sorted(root.glob("*.md"))
    if not files:
        raise ValueError("База знаний пуста или недоступна")
    documents = []
    for file in files:
        stat = file.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        documents.append((file.name, _read_markdown(file, signature)))
    return tuple(documents)


@lru_cache(maxsize=1)
def _parse_documents(documents: tuple[tuple[str, str], ...]) -> tuple[KBDirectAnswer, ...]:
    items = {}
    for name, content in documents:
        parsed = parse_md_to_qa(name, content)
        question_count = len(re.findall(r"(?m)^\s*###\s*Q:", content))
        if not parsed or len(parsed) != question_count:
            raise ValueError(f"Некорректный формат вопросов и ответов: {name}")
        for qa in parsed:
            key = normalize_question(qa.question)
            if not key or not qa.answer.strip():
                raise ValueError(f"Пустой вопрос или ответ: {name}")
            if key in items and items[key].answer != qa.answer:
                raise ValueError(f"Противоречивые ответы на вопрос: {qa.question}")
            items.setdefault(key, KBDirectAnswer(qa.question, qa.answer, qa.doc))
    if not items:
        raise ValueError("В базе знаний нет вопросов и ответов")
    return tuple(items.values())


def load_direct_qa() -> tuple[KBDirectAnswer, ...]:
    return _parse_documents(read_documents())


@lru_cache(maxsize=1)
def _by_question(cards: tuple[KBDirectAnswer, ...]) -> dict[str, KBDirectAnswer]:
    return {normalize_question(card.question): card for card in cards}


def find_direct_answer(message: str) -> KBDirectAnswer | None:
    key = normalize_question(message)
    return _by_question(load_direct_qa()).get(key)


@lru_cache(maxsize=1)
def _question_vocabulary(cards: tuple[KBDirectAnswer, ...]) -> frozenset[str]:
    return frozenset(word for card in cards for word in normalize_question(card.question).split()
                     if word.isalpha())


def _deletions(word: str) -> set[str]:
    return {word[:i] + word[i+1:] for i in range(len(word))}


@lru_cache(maxsize=1)
def _spelling_index(vocabulary: frozenset[str]) -> tuple[dict[str, set[str]], int]:
    # У слов на расстоянии одной замены есть общий вариант с удалённой буквой.
    by_deletion = defaultdict(set)
    for word in vocabulary:
        for short in _deletions(word):
            by_deletion[short].add(word)
    return dict(by_deletion), max(map(len, vocabulary), default=0)


def _one_letter_apart(word: str, other: str) -> bool:
    """Одна замена, вставка или удаление."""
    if len(word) == len(other):
        return sum(a != b for a, b in zip(word, other)) == 1
    shorter, longer = sorted((word, other), key=len)
    if len(longer) != len(shorter) + 1:
        return False
    for i, char in enumerate(shorter):
        if char != longer[i]:
            return shorter[i:] == longer[i + 1:]
    return True


def spelling_variant(message: str) -> str | None:
    """Исправляет только одно слово, если в словаре вопросов есть единственный сосед."""
    words = normalize_question(message).split()
    if len(words) < 2:
        return None
    vocab = _question_vocabulary(load_direct_qa())
    changed = False
    for i, word in enumerate(words):
        if word in vocab or not re.fullmatch(r"[а-я]{5,}", word):
            continue
        index, longest = _spelling_index(vocab)
        if len(word) > longest + 1:
            continue
        shorter = _deletions(word)
        candidates = shorter & vocab
        candidates.update(index.get(word, ()))
        for key in shorter:
            candidates.update(index.get(key, ()))
        choices = (other for other in candidates if _one_letter_apart(word, other))
        first = next(choices, None)
        if first is None or next(choices, None) is not None:
            continue
        if changed:
            return None
        words[i] = first
        changed = True
    return " ".join(words) if changed else None


def clear_direct_cache() -> None:
    _read_markdown.cache_clear()
    _by_question.cache_clear()
    _parse_documents.cache_clear()
    _question_vocabulary.cache_clear()
    _spelling_index.cache_clear()
