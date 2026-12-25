"""Запускать только на отдельной базе с именем, заканчивающимся на _test."""
import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.config import settings
from app.repositories.qa_repository import QARepository
from app.repositories.chunk_repository import ChunkRepository
from app.services.ingest import ingest_kb
from app.services.kb_version import index_is_current
from app.services.retriever import to_pgvector_literal

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = [pytest.mark.integration, pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL не задан")]


class NLP:
    def lemmas_string(self, value):
        return value.lower()

    def embed(self, value):
        return [1.] + [0.] * 311


@pytest.fixture
def database(tmp_path, monkeypatch):
    assert make_url(URL).database.endswith("_test"), "Нужна отдельная тестовая база *_test"
    from alembic import command
    from alembic.config import Config
    monkeypatch.setattr(settings, "database_url", URL)
    monkeypatch.setattr(settings, "kb_dir", str(tmp_path))
    (tmp_path / "sample.md").write_text("### Q: Лицевой счёт?\nA: Исходный ответ.", encoding="utf-8")
    command.upgrade(Config("alembic.ini"), "head")
    engine = create_engine(URL)
    with Session(engine) as db:
        try:
            ingest_kb(db, NLP())
            yield db, tmp_path
        finally:
            db.rollback()
            for table in ("kb_qa", "kb_chunks", "kb_index_state"):
                db.execute(text(f"DELETE FROM {table}"))
            db.commit()
    engine.dispose()


def test_migration_exact_search_and_real_vector_operators(database):
    db, _ = database
    assert index_is_current(db)
    assert QARepository.find_exact_by_normalized_question(db, "лицевой счет")["answer"] == "Исходный ответ."
    embedding = to_pgvector_literal(NLP().embed("test"))
    rows = QARepository.find_hybrid_candidates(db, embedding, "Лицевой счёт?", 8)
    assert rows[0]["semantic_score"] == pytest.approx(1)
    assert rows[0]["trigram_score"] == pytest.approx(1)
    assert ChunkRepository.find_by_embedding(db, embedding, None)
    indexes = db.execute(text("SELECT indexname FROM pg_indexes WHERE tablename IN ('kb_qa', 'kb_chunks')")).scalars().all()
    assert not any("ivfflat" in name for name in indexes)


def test_sql_parameters_keep_injection_as_data(database):
    db, _ = database
    value = "'; DROP TABLE kb_qa; --"
    assert QARepository.find_exact_by_normalized_question(db, value) is None
    QARepository.suggest_questions(db, value, 5)
    assert db.execute(text("SELECT count(*) FROM kb_qa")).scalar_one() == 1


def test_failed_write_restores_previous_rows_and_version(database):
    db, root = database
    old_hash = db.execute(text("SELECT fingerprint FROM kb_index_state WHERE id=1")).scalar_one()
    (root / "sample.md").write_text("### Q: Новый вопрос?\nA: Новый ответ.", encoding="utf-8")
    class BadNLP(NLP):
        def embed(self, value):
            return [1.] * 311
    with pytest.raises(Exception):
        ingest_kb(db, BadNLP())
    assert db.execute(text("SELECT answer FROM kb_qa")).scalar_one() == "Исходный ответ."
    assert db.execute(text("SELECT fingerprint FROM kb_index_state WHERE id=1")).scalar_one() == old_hash
    assert not index_is_current(db)


def test_repeated_ingestion_does_not_duplicate_rows(database):
    db, _ = database
    ingest_kb(db, NLP())
    assert db.execute(text("SELECT count(*) FROM kb_qa")).scalar_one() == 1
    assert db.execute(text("SELECT count(*) FROM kb_chunks")).scalar_one() == 1
    assert index_is_current(db)


def test_hybrid_repository_does_not_truncate_to_semantic_top8(database):
    from app.db.models import KBQA
    db, _ = database
    for i in range(12):
        db.add(KBQA(doc="fixture.md", question=f"Вопрос {i}", answer="Ответ", question_lemmas="",
                    embedding=NLP().embed("")))
    db.commit()
    rows = QARepository.find_hybrid_candidates(db, to_pgvector_literal(NLP().embed("")), "Вопрос 11", 8)
    assert len(rows) == 13
    assert any(row["question"] == "Вопрос 11" for row in rows)


def test_hybrid_uses_persisted_lemmas_and_keeps_raw_trigrams(database):
    from app.db.models import KBQA
    db, _ = database
    db.add(KBQA(doc='morph.md', question='О сроках поверки', question_lemmas='о срок поверка',
                answer='Проверить в документах.', embedding=NLP().embed('')))
    db.commit()
    vector = to_pgvector_literal(NLP().embed(''))
    def score(query, lemmas):
        rows = QARepository.find_hybrid_candidates(db, vector, query, 8, query_lemmas=lemmas)
        return next(r['trigram_score'] for r in rows if r['doc']=='morph.md')
    assert score('О сроке поверок', '') < 1
    assert score('О сроке поверок', 'о срок поверка') == pytest.approx(1)
    assert score('О сроках поверки', '') == pytest.approx(1)
