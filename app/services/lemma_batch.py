from collections import deque
from concurrent.futures import Future
from itertools import islice
from threading import Condition


class LemmaBatch:
    """Объединяет уже ожидающие тексты без таймера и фонового потока."""

    def __init__(self, process, limit=8):
        self.process = process
        self.limit = limit
        self._queue = deque()
        self._busy = False
        self._condition = Condition()

    def get(self, text):
        result = Future()
        with self._condition:
            self._queue.append((text, result))
            while self._busy or self._queue[0][1] is not result:
                self._condition.wait()
                if result.done():
                    return result.result()
            self._busy = True
            group = list(islice(self._queue, self.limit))
            for _ in group:
                self._queue.popleft()
        try:
            values = list(self.process([item[0] for item in group]))
            if len(values) != len(group):
                raise ValueError("Неполный результат лемматизации")
            for (_, future), value in zip(group, values):
                future.set_result(value)
        except BaseException as exc:
            for _, future in group:
                if not future.done():
                    future.set_exception(exc)
            raise
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()
        return result.result()
