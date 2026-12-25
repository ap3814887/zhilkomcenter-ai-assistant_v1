"""Доменные веса последнего блока ruBERT. Остальные веса берутся из закреплённой ревизии."""
import hashlib
from functools import lru_cache
from pathlib import Path

from app.core.config import settings

WEIGHTS = Path(__file__).resolve().parents[1] / 'data/encoder/last_block.safetensors'


@lru_cache(maxsize=4)
def _digest(path, mtime_ns, size):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoder_signature():
    if not settings.domain_encoder_enabled:
        return 'base'
    stat = WEIGHTS.stat()
    return _digest(WEIGHTS, stat.st_mtime_ns, stat.st_size)


def apply_weights(model):
    if settings.domain_encoder_enabled:
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(str(WEIGHTS), framework='pt') as f:
            meta = f.metadata() or {}
        if (meta.get('model'), meta.get('revision')) != (settings.embedding_model, settings.embedding_revision):
            raise ValueError('Доменные веса рассчитаны для другой ревизии базовой модели.')
        model.encoder.layer[-1].load_state_dict(load_file(str(WEIGHTS)), strict=True)
