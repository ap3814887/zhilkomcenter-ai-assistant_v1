from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.nlp import NLP


@dataclass
class RetrievedChunk:
    doc: str
    score: float
    text: str


def to_pgvector_literal(v: List[float]) -> str:
    # pgvector принимает литерал вида: '[0.1,0.2,...]'
    return '[' + ','.join(f'{x:.8f}' for x in v) + ']'


def clean_excerpt(text: str, max_sentences: int = 2, max_chars: int = 380) -> str:
    """Делаем «человеческую» выжимку из чанка: без обрывков слов/строк."""
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"#+\s*", "", t)  # заголовки
    t = re.sub(r"\*\*", "", t)  # жирный
    t = re.sub(r"[_`]", "", t)
    t = re.sub(r"\s+", " ", t).strip()

    parts = re.split(r"(?<=[\.!\?])\s+", t)
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return (t[:max_chars] + "…") if len(t) > max_chars else t

    out = " ".join(parts[:max_sentences]).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0] + "…"
    return out



def _norm_key(s: str) -> str:
    """Нормализация N(·): lower, удаление пунктуации/спецсимволов, схлопывание пробелов.
    Используется для строгого сопоставления 'как в справочнике', но устойчивее к мелким вариациям.
    """
    s = (s or "").lower()
    s = re.sub(r"[^0-9a-zа-яё]+", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class Retriever:
    def __init__(self, nlp: NLP):
        self._nlp = nlp

    def exact(self, db: Session, message: str) -> Optional[dict]:
        """Точное сопоставление вопроса.

        В отчёте описано нормализованное сравнение N(s)=N(q).
        Здесь используем устойчивую нормализацию (lower + удаление пунктуации + схлопывание пробелов),
        но сохраняем детерминированность: ответ выдаётся только при полном совпадении норм-ключей.
        """
        qn = _norm_key(message)

        sql = """
        SELECT question, answer, doc
        FROM kb_qa
        WHERE btrim(regexp_replace(regexp_replace(lower(question), '[^0-9a-zа-яё]+', ' ', 'g'), '[[:space:]]+', ' ', 'g')) = :qn
        LIMIT 1
        """
        row = db.execute(text(sql), {"qn": qn}).mappings().first()
        return dict(row) if row else None

    def fuzzy_best(self, db: Session, message: str) -> Optional[dict]:
        """Лучшее семантическое совпадение по вопросам (kb_qa) без пороговой фильтрации.
        Возвращает словарь с score в диапазоне 0..1 или None, если таблица пуста.
        """
        qemb = self._nlp.embed(message)
        sql = """
        SELECT question, answer, doc, 1 - (embedding <=> CAST(:qemb AS vector)) AS score
        FROM kb_qa
        ORDER BY embedding <=> CAST(:qemb AS vector)
        LIMIT 1;
        """
        row = db.execute(text(sql), {"qemb": to_pgvector_literal(qemb)}).mappings().first()
        if not row:
            return None
        return {
            "question": row["question"],
            "answer": row["answer"],
            "doc": row["doc"],
            "score": float(row["score"]),
        }


    def fuzzy(self, db: Session, message: str) -> Optional[dict]:
        qemb = self._nlp.embed(message)
        sql = """
        SELECT question, answer, doc, 1 - (embedding <=> CAST(:qemb AS vector)) AS score
        FROM kb_qa
        ORDER BY embedding <=> CAST(:qemb AS vector)
        LIMIT 1;
        """
        row = db.execute(text(sql), {"qemb": to_pgvector_literal(qemb)}).mappings().first()
        if not row:
            return None
        if float(row["score"]) < float(settings.min_sim):
            return None
        return {
            "question": row["question"],
            "answer": row["answer"],
            "doc": row["doc"],
            "score": float(row["score"]),
        }

    def rag(self, db: Session, message: str, top_k: int = 4) -> List[RetrievedChunk]:
        qemb = self._nlp.embed(message)
        sql = """
        SELECT doc, text, 1 - (embedding <=> CAST(:qemb AS vector)) AS score
        FROM kb_chunks
        ORDER BY embedding <=> CAST(:qemb AS vector)
        LIMIT :k;
        """
        rows = db.execute(text(sql), {"qemb": to_pgvector_literal(qemb), "k": top_k}).mappings().all()

        # Фильтруем по порогу уверенности (иначе пользователю прилетают «обрывки»)
        filtered = [r for r in rows if float(r.get("score", 0.0)) >= float(settings.rag_min_score)]

        return [
            RetrievedChunk(
                doc=r["doc"],
                score=float(r["score"]),
                text=clean_excerpt(r["text"]),
            )
            for r in filtered
        ]

    def suggest(self, db: Session, query: str, limit: int = 5) -> List[str]:
        """Подсказки по похожим вопросам из Q/A (pg_trgm similarity)."""
        sql = """
        SELECT question
        FROM kb_qa
        WHERE similarity(question, :q) > 0.20
        ORDER BY similarity(question, :q) DESC
        LIMIT :n;
        """
        rows = db.execute(text(sql), {"q": query, "n": limit}).mappings().all()
        return [r["question"] for r in rows]
