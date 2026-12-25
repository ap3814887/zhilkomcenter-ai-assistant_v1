from collections import OrderedDict
from concurrent.futures import Future
from hashlib import blake2b
from secrets import token_bytes
from threading import Lock
from typing import Callable


class QueryVectors:
    """Ограниченный кэш одного энкодера. Текст запросов в кэше не хранится."""

    def __init__(self, encode: Callable[[str], list[float]], capacity: int):
        self.encode = encode
        self.capacity = capacity
        self._key = token_bytes(16)
        self._values: OrderedDict[bytes, tuple[float, ...]] = OrderedDict()
        self._pending: dict[bytes, Future] = {}
        self._lock = Lock()

    def get(self, text: str) -> list[float]:
        if self.capacity == 0:
            return self.encode(text)
        key = blake2b(text.encode("utf-8"), key=self._key, digest_size=32).digest()
        with self._lock:
            value = self._values.get(key)
            if value is not None:
                self._values.move_to_end(key)
                return list(value)
            future = self._pending.get(key)
            owner = future is None
            if owner:
                future = self._pending[key] = Future()
        if not owner:
            return list(future.result())
        try:
            value = tuple(self.encode(text))
        except BaseException as error:
            with self._lock:
                future.set_exception(error)
                del self._pending[key]
            raise
        with self._lock:
            self._values[key] = value
            if len(self._values) > self.capacity:
                self._values.popitem(last=False)
            future.set_result(value)
            del self._pending[key]
        return list(value)
