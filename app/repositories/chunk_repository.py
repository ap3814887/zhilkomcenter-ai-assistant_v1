from __future__ import annotations

from typing import Any

from sqlalchemy import text

from app.db.session import ReadSource, read_session


class ChunkRepository:
    """DAO-слой для работы с фрагментами документов kb_chunks."""

    @staticmethod
    def find_by_embedding(db: ReadSource, query_embedding: str, limit: int | None) -> list[dict[str, Any]]:
        # SQL статический, пользовательские значения передаются только параметрами.
        sql = text(
            """
            SELECT doc, text, 1 - (embedding <=> CAST(:query_embedding AS vector)) AS semantic_score
            FROM kb_chunks
            ORDER BY embedding <=> CAST(:query_embedding AS vector)
            LIMIT :limit
            """
        )
        with read_session(db) as session:
            rows = session.execute(sql, {"query_embedding": query_embedding, "limit": int(limit) if limit is not None else None}).mappings().all()
        return [dict(row) for row in rows]
