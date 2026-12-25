from collections import OrderedDict
from concurrent.futures import Future
from hashlib import blake2b
from secrets import token_bytes
from threading import Lock


class SearchCache:
    """Кэш публичных результатов гибридного поиска одного экземпляра сервиса."""

    def __init__(self, capacity):
        self.capacity = capacity
        self._secret = token_bytes(32)
        self._entries = OrderedDict()
        self._pending = {}
        self._lock = Lock()

    def key(self, version, message):
        digest = blake2b(message.encode(), key=self._secret, digest_size=32).digest()
        return version, digest

    def resolve(self, key, search):
        with self._lock:
            response = self._entries.get(key)
            if response is not None:
                self._entries.move_to_end(key)
                return response.model_copy(deep=True)
            future = self._pending.get(key)
            owner = future is None
            if owner:
                future = self._pending[key] = Future()
        if not owner:
            return future.result().model_copy(deep=True)
        try:
            result = search()
            shared = result.model_copy(deep=True)
            with self._lock:
                self._entries[key] = shared
                if len(self._entries) > self.capacity:
                    self._entries.popitem(last=False)
            future.set_result(shared)
            return result
        except BaseException as error:
            future.set_exception(error)
            raise
        finally:
            with self._lock:
                del self._pending[key]
