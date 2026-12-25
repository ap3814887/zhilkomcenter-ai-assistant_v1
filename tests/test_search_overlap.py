from concurrent.futures import ThreadPoolExecutor
from threading import Event
from app.services.search_cache import SearchCache
from app.schemas import ChatResponse


def test_duplicated_search_runs_once_and_returns_independent_responses():
    cache = SearchCache(2)
    key = cache.key("v1", "оплата")
    started, release = Event(), Event()
    calls = []
    def search():
        calls.append(1)
        started.set()
        assert release.wait(5)
        return ChatResponse(answer="Материал", match_type="hybrid")
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(cache.resolve, key, search) for _ in range(12)]
        assert started.wait(5)
        release.set()
        results = [f.result(5) for f in futures]
    assert len(calls) == 1 and all(r == results[0] for r in results)
    assert len({id(r) for r in results}) == 12
