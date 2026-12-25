import asyncio
from threading import Event

import pytest

from app.services.index_checks import IndexChecks


def test_concurrent_checks_share_io_and_later_requests_recheck_even_after_errors():
    async def run():
        gate = IndexChecks()
        started, release = Event(), Event()
        calls = []
        def probe(source):
            calls.append(source)
            if len(calls) == 1:
                started.set()
                assert release.wait(5)
                raise ValueError("failed")
            return len(calls)
        owner = asyncio.create_task(gate.run("db", probe))
        await asyncio.to_thread(started.wait, 5)
        peers = [asyncio.create_task(gate.run("db", probe)) for _ in range(20)]
        await asyncio.sleep(0)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        release.set()
        results = await asyncio.gather(*peers, return_exceptions=True)
        assert all(isinstance(v, ValueError) for v in results)
        assert calls == ["db"]
        assert await gate.run("db", probe) == 2
        assert await gate.run("db", probe) == 3
    asyncio.run(run())
