from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from app.services.query_vectors import QueryVectors


def test_same_query_reuses_a_vector_and_failures_can_be_retried():
    calls = []
    def encode(text):
        calls.append(text)
        if calls == ["показания"]:
            raise ValueError("encoder unavailable")
        return [float(len(text))]

    cache = QueryVectors(encode, capacity=1)
    with pytest.raises(ValueError):
        cache.get("показания")
    value = cache.get("показания")
    value[0] = 0
    assert cache.get("показания") == [9.0]
    assert cache.get("Офисы") == [5.0]
    assert cache.get("показания") == [9.0]
    assert calls == ["показания", "показания", "Офисы", "показания"]


def test_identical_concurrent_queries_share_work_other_queries_proceed():
    waiting = Event()
    release = Event()
    calls = []
    def encode(text):
        calls.append(text)
        if text == "показания":
            waiting.set()
            assert release.wait(5)
        return [float(len(text))]

    cache = QueryVectors(encode, capacity=2)
    with ThreadPoolExecutor(max_workers=5) as pool:
        requests = [pool.submit(cache.get, "показания") for _ in range(4)]
        try:
            assert waiting.wait(5)
            assert pool.submit(cache.get, "оплата").result(5) == [6.0]
        finally:
            release.set()
        assert all(f.result(5) == [9.0] for f in requests)
    assert calls.count("показания") == 1


def test_cache_can_be_disabled():
    calls = []
    cache = QueryVectors(lambda s: calls.append(s) or [1.0], capacity=0)
    cache.get("новый")
    cache.get("новый")
    assert calls == ["новый", "новый"]


def test_hybrid_and_suggest_share_candidates_but_keep_their_own_scores(monkeypatch):
    from app.repositories.qa_repository import QARepository
    from app.services.retriever import Retriever

    calls = []
    class NLP:
        def embed(self, text):
            return [1.]

    def fetch(**kwargs):
        calls.append(kwargs["query_text"])
        return [{"question": "Выбор А?", "answer": "А.", "doc": "test.md",
                 "semantic_score": .01, "trigram_score": .99, "question_trigram_score": 0.}]

    monkeypatch.setattr(QARepository, "find_hybrid_candidates", fetch)
    local = Retriever(NLP()).for_request()
    assert local.hybrid_best(None, "пример").trigram_score == .99
    assert local.suggest(None, "пример") == []
    assert calls == ["пример"]
    local.suggest(None, "другой")
    assert calls == ["пример", "другой"]
