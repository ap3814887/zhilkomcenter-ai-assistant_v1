import pytest

from app.core.config import settings
from app.services.ingest import ingest_kb
from app.services.kb_memory import load_direct_qa
from app.services.kb_version import fingerprint


class NLP:
    def lemmas_string(self, text):
        return text.lower()

    def embed(self, text):
        return [1.0] + [0.0] * 311


class FakeDB:
    def __init__(self, fail_commit=False):
        self.events = []
        self.fail_commit = fail_commit

    def execute(self, statement, params=None):
        self.events.append("execute")

    def query(self, model):
        return self

    def delete(self):
        self.events.append("delete")

    def add_all(self, items):
        self.events.append("add")

    def commit(self):
        self.events.append("commit")
        if self.fail_commit:
            raise RuntimeError("DB failure")

    def rollback(self):
        self.events.append("rollback")


@pytest.fixture
def kb(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "kb_dir", str(tmp_path))
    file = tmp_path / "sample.md"
    file.write_text("### Q: Вопрос?\nA: Ответ.", encoding="utf-8")
    return file


def test_embedding_failure_does_not_touch_database(kb):
    class FailingNLP(NLP):
        def embed(self, text):
            raise RuntimeError("model failure")
    db = FakeDB()
    with pytest.raises(RuntimeError):
        ingest_kb(db, FailingNLP())
    assert db.events == []


def test_commit_failure_rolls_back(kb):
    db = FakeDB(fail_commit=True)
    with pytest.raises(RuntimeError):
        ingest_kb(db, NLP())
    assert db.events == ["execute", "delete", "delete", "add", "execute", "commit", "rollback"]


def test_ingestion_commits_only_once(kb):
    db = FakeDB()
    stats = ingest_kb(db, NLP())
    assert stats["inserted_qa"] == 1
    assert stats["inserted_chunks"] == 1
    assert db.events.count("commit") == 1


def test_modified_file_invalidates_direct_cache_and_fingerprint(kb):
    before = fingerprint()
    assert load_direct_qa()[0].answer == "Ответ."
    kb.write_text("### Q: Вопрос?\nA: Новый ответ.", encoding="utf-8")
    assert fingerprint() != before
    assert load_direct_qa()[0].answer == "Новый ответ."


def test_conflicting_questions_fail_before_database_changes(kb):
    kb.write_text("### Q: Счёт?\nA: Один.\n### Q: Счет!\nA: Другой.", encoding="utf-8")
    db = FakeDB()
    with pytest.raises(ValueError, match="Противоречивые"):
        ingest_kb(db, NLP())
    assert not db.events


def test_files_changed_during_embedding_do_not_replace_database(kb):
    class ChangingNLP(NLP):
        def embed(self, text):
            kb.write_text("### Q: Новый?\nA: Текст.", encoding="utf-8")
            return super().embed(text)
    db = FakeDB()
    with pytest.raises(RuntimeError, match="изменился"):
        ingest_kb(db, ChangingNLP())
    assert db.events == ["execute", "rollback"]
