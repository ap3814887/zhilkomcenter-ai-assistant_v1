import asyncio

from anyio import to_thread


class IndexChecks:
    """Одна незавершённая проверка на источник БД в цикле событий приложения."""

    def __init__(self):
        self._running = {}

    async def run(self, source, check):
        task = self._running.get(source)
        if task is None:
            task = asyncio.create_task(self._check(source, check))
            self._running[source] = task
            task.add_done_callback(self._observe_completion)
        return await asyncio.shield(task)

    @staticmethod
    def _observe_completion(task):
        # Клиенты могут отключиться до завершения проверки.
        if not task.cancelled():
            task.exception()

    async def _check(self, source, check):
        try:
            return await to_thread.run_sync(check, source)
        finally:
            del self._running[source]
