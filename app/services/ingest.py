from __future__ import annotations

import os
from sqlalchemy.orm import Session
from sqlalchemy import select

from app.core.config import settings
from app.db.models import KBQA, KBChunk
from app.services.nlp import NLPService
from app.utils.md_parser import parse_md_to_qa, parse_md_to_chunks


def ingest_kb(db: Session, nlp: NLPService) -> dict:
    """Загрузка базы знаний из md в Postgres.

    Важно:
    - В md может встретиться один и тот же **вопрос** несколько раз (как заголовок/повтор).
      Тогда при вставке мы получаем ошибку по уникальному ключу (doc, question).
    - Поэтому мы делаем ДЕДУПЛИКАЦИЮ на уровне текущего запуска инжеста,
      а также проверяем наличие в БД.

    """
    kb_dir = settings.kb_path
    if not os.path.isdir(kb_dir):
        raise RuntimeError(f"Папка базы знаний не найдена: {kb_dir}")

    md_files = sorted([f for f in os.listdir(kb_dir) if f.lower().endswith(".md")])
    if not md_files:
        raise RuntimeError(f"В папке {kb_dir} нет md-файлов")

    inserted_qa = 0
    inserted_chunks = 0

    # Дедупликация в рамках одного запуска инжеста
    seen_qa: set[tuple[str, str]] = set()      # (doc, question)
    seen_chunk: set[tuple[str, int]] = set()   # (doc, chunk_id)

    for fname in md_files:
        path = os.path.join(kb_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            md_text = f.read()

        # 1) Точные QA
        for qa in parse_md_to_qa(fname, md_text):
            key = (qa.doc, qa.question)
            if key in seen_qa:
                continue
            seen_qa.add(key)

            exists = db.execute(
                select(KBQA.id).where(KBQA.doc == qa.doc, KBQA.question == qa.question)
            ).first()
            if exists:
                continue

            db.add(
                KBQA(
                    doc=qa.doc,
                    question=qa.question,
                    answer=qa.answer,
                    question_lemmas=nlp.lemmas_string(qa.question),
                    embedding=nlp.embed(qa.question),
                )
            )
            inserted_qa += 1

        # 2) Чанки (контекст)
        for ch in parse_md_to_chunks(fname, md_text, settings.chunk_size, settings.chunk_overlap):
            ckey = (ch.doc, ch.chunk_id)
            if ckey in seen_chunk:
                continue
            seen_chunk.add(ckey)

            exists = db.execute(
                select(KBChunk.id).where(KBChunk.doc == ch.doc, KBChunk.chunk_id == ch.chunk_id)
            ).first()
            if exists:
                continue

            db.add(
                KBChunk(
                    doc=ch.doc,
                    chunk_id=ch.chunk_id,
                    text=ch.text,
                    embedding=nlp.embed(ch.text),
                )
            )
            inserted_chunks += 1

    db.commit()

    return {
        "md_files": len(md_files),
        "inserted_qa": inserted_qa,
        "inserted_chunks": inserted_chunks,
    }
