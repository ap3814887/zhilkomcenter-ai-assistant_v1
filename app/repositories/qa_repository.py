from __future__ import annotations

from typing import Any

from sqlalchemy import text

from app.db.session import ReadSource, read_session


class QARepository:
    """DAO-слой для работы с таблицей kb_qa.

    Важно для информационной безопасности: все значения пользовательского
    ввода передаются в запросы как bind-параметры (:name), а не собираются
    через конкатенацию SQL-строк. Это снижает риск SQL-инъекций.
    """

    @staticmethod
    def find_exact_by_normalized_question(db: ReadSource, normalized_question: str) -> dict[str, Any] | None:
        sql = text(
            """
            SELECT question, answer, doc
            FROM kb_qa
            WHERE btrim(
                regexp_replace(
                    regexp_replace(replace(lower(question), 'ё', 'е'), '[^0-9a-zа-яе]+', ' ', 'g'),
                    '[[:space:]]+', ' ', 'g'
                )
            ) = :normalized_question
            ORDER BY doc, id
            LIMIT 1
            """
        )
        with read_session(db) as session:
            row = session.execute(sql, {"normalized_question": normalized_question}).mappings().first()
        return dict(row) if row else None

    @staticmethod
    def find_best_by_embedding(db: ReadSource, query_embedding: str) -> dict[str, Any] | None:
        sql = text(
            """
            SELECT question, answer, doc, 1 - (embedding <=> CAST(:query_embedding AS vector)) AS score
            FROM kb_qa
            ORDER BY embedding <=> CAST(:query_embedding AS vector)
            LIMIT 1
            """
        )
        with read_session(db) as session:
            row = session.execute(sql, {"query_embedding": query_embedding}).mappings().first()
        return dict(row) if row else None

    @staticmethod
    def find_hybrid_candidates(db: ReadSource, query_embedding: str, query_text: str, limit: int,
                               query_lemmas: str = "") -> list[dict[str, Any]]:
        sql = text(
            """
            SELECT
                question,
                answer,
                doc,
                1 - (embedding <=> CAST(:query_embedding AS vector)) AS semantic_score,
                similarity(replace(lower(question), 'ё', 'е'), :query_text) AS question_trigram_score,
                CASE WHEN length(:query_lemmas) > 0 THEN
                    similarity(replace(lower(coalesce(question_lemmas, '')), 'ё', 'е'), :query_lemmas)
                ELSE 0.0 END AS lemma_trigram_score
            FROM kb_qa
            ORDER BY id
            """
        )
        with read_session(db) as session:
            rows = session.execute(
                sql,
                {
                    "query_embedding": query_embedding,
                    "query_text": query_text.lower().replace("ё", "е"),
                    "query_lemmas": query_lemmas.lower().replace("ё", "е"),
                },
            ).mappings().all()
        candidates = []
        for row in rows:
            candidate = dict(row)
            candidate["trigram_score"] = max(candidate["question_trigram_score"],
                                             candidate.pop("lemma_trigram_score"))
            candidates.append(candidate)
        return candidates

    @staticmethod
    def suggest_questions(db: ReadSource, query_text: str, limit: int) -> list[str]:
        sql = text(
            """
            SELECT question
            FROM kb_qa
            WHERE similarity(question, :query_text) > 0.20
            ORDER BY similarity(question, :query_text) DESC
            LIMIT :limit
            """
        )
        with read_session(db) as session:
            rows = session.execute(sql, {"query_text": query_text, "limit": int(limit)}).mappings().all()
        return [str(row["question"]) for row in rows]
