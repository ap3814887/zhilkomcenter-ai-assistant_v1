from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import KBQA, KBChunk
from app.services.kb_memory import _parse_documents, read_documents, clear_direct_cache
from app.services.kb_version import fingerprint
from app.utils.md_parser import parse_md_to_chunks

if TYPE_CHECKING:
    from app.services.nlp import NLPService


def ingest_kb(db: Session, nlp: "NLPService") -> dict:
    documents = read_documents()
    version = fingerprint(documents)
    questions = _parse_documents(documents)
    # Сначала готовим все векторы. Рабочая база пока остаётся доступной.
    qa_rows = [KBQA(doc=item.doc, question=item.question, answer=item.answer,
                   question_lemmas=nlp.lemmas_string(item.question),
                   embedding=nlp.embed(item.question)) for item in questions]
    chunk_rows = []
    seen = set()
    for name, content in documents:
        for chunk in parse_md_to_chunks(name, content, settings.chunk_size, settings.chunk_overlap):
            if (name, chunk.question, chunk.text) in seen:
                continue
            seen.add((name, chunk.question, chunk.text))
            chunk_rows.append(KBChunk(doc=name, chunk_id=chunk.chunk_id, text=chunk.text,
                                      embedding=nlp.embed(chunk.embedding_text)))
    if not chunk_rows:
        raise ValueError("В базе знаний нет текстовых фрагментов")
    try:
        # Сериализуем одновременные переиндексации до удаления строк.
        db.execute(text("SELECT pg_advisory_xact_lock(746291)"))
        if fingerprint() != version:
            raise RuntimeError("Markdown изменился во время индексации. Повторите команду")
        db.query(KBQA).delete()
        db.query(KBChunk).delete()
        db.add_all(qa_rows + chunk_rows)
        db.execute(text("""
            INSERT INTO kb_index_state (id, fingerprint) VALUES (1, :fingerprint)
            ON CONFLICT (id) DO UPDATE SET fingerprint = EXCLUDED.fingerprint
        """), {"fingerprint": version})
        db.commit()
    except Exception:
        db.rollback()
        raise
    clear_direct_cache()
    return {"md_files": len(documents), "inserted_qa": len(qa_rows),
            "inserted_chunks": len(chunk_rows), "fingerprint": version, "skipped": False}
