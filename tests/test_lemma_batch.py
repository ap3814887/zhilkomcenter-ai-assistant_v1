from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from app.services.lemma_batch import LemmaBatch


def test_parallel_inputs_keep_order_and_errors_do_not_stall_later_queries():
    started, release = Event(), Event()
    batches = []
    def process(texts):
        batches.append(texts)
        if texts == ["first"]:
            started.set()
            assert release.wait(5)
        if "error" in texts:
            raise ValueError("processing")
        return [text.upper() for text in texts]

    batch = LemmaBatch(process, limit=4)
    with ThreadPoolExecutor(max_workers=9) as pool:
        first = pool.submit(batch.get, "first")
        assert started.wait(5)
        rest = [pool.submit(batch.get, str(i)) for i in range(8)]
        try:
            from time import monotonic, sleep
            end = monotonic() + 3
            while monotonic() < end:
                with batch._condition:
                    if len(batch._queue) == 8:
                        break
                sleep(.001)
        finally:
            release.set()
        assert first.result(5) == "FIRST"
        assert [r.result(5) for r in rest] == [str(i) for i in range(8)]
    assert [len(b) for b in batches] == [1, 4, 4]
    with pytest.raises(ValueError):
        batch.get("error")
    assert batch.get("next") == "NEXT"
