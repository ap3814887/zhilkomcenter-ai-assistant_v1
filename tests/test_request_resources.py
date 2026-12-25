from threading import Event
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from app.repositories.chunk_repository import ChunkRepository
from app.repositories.qa_repository import QARepository
from app.services import kb_version
from app.services.retriever import Retriever


def test_file_check_releases_the_only_connection_before_hashing(monkeypatch):
    engine = create_engine("sqlite://", poolclass=QueuePool, pool_size=1,
                           max_overflow=0, pool_timeout=0.5,
                           connect_args={"check_same_thread": False})
    sessions = sessionmaker(engine)
    hashing = Event()
    done = Event()

    def fingerprint():
        hashing.set()
        assert done.wait(timeout=5)
        return "version"

    monkeypatch.setattr(kb_version, "fingerprint", fingerprint)
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE kb_index_state (id INT, fingerprint TEXT)"))
            conn.execute(text("INSERT INTO kb_index_state VALUES (1, 'version')"))
            for table in ("kb_qa", "kb_chunks"):
                conn.execute(text(f"CREATE TABLE {table} (id INT)"))
                conn.execute(text(f"INSERT INTO {table} VALUES (1)"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            response = pool.submit(kb_version.index_is_current, sessions)
            try:
                assert hashing.wait(timeout=5)
                with sessions() as other:
                    assert other.scalar(text("SELECT 1")) == 1
            finally:
                done.set()
            assert response.result(timeout=5)
        assert engine.pool.checkedout() == 0
    finally:
        engine.dispose()


def test_each_http_request_encodes_its_query_only_once(monkeypatch):
    calls = []

    class NLP:
        def embed(self, query):
            calls.append(query)
            return [1.0]

    monkeypatch.setattr(QARepository, "find_hybrid_candidates", lambda **kw: [])
    monkeypatch.setattr(ChunkRepository, "find_by_embedding", lambda **kw: [])
    retriever = Retriever(NLP())
    for _ in range(2):
        local = retriever.for_request()
        assert local.hybrid_best(None, "порядок оплаты") is None
        assert local.rag(None, "порядок оплаты") == []
        assert local.suggest(None, "порядок оплаты") == []
    assert calls == ["порядок оплаты", "порядок оплаты"]
