import hashlib
import json
from functools import lru_cache

from sqlalchemy import text

from app.core.config import settings
from app.db.session import read_session
from app.services.kb_memory import read_documents
from app.services.encoder_weights import encoder_signature


def fingerprint(documents=None) -> str:
    documents = read_documents() if documents is None else tuple(documents)
    return _fingerprint(documents, settings.embedding_model, settings.embedding_revision,
                        settings.spacy_model, settings.chunk_size, settings.chunk_overlap,
                        encoder_signature())


@lru_cache(maxsize=2)
def _fingerprint(documents, model, revision, spacy_model, chunk_size, overlap, encoder):
    payload = {
        "documents": documents,
        "embedding_model": model,
        "embedding_revision": revision,
        "spacy_model": spacy_model,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "pipeline": 3,
        "domain_encoder": encoder,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def index_is_current(db) -> bool:
    with read_session(db) as session:
        row = session.execute(text("""
            SELECT fingerprint, EXISTS (SELECT 1 FROM kb_qa) AS has_qa,
                   EXISTS (SELECT 1 FROM kb_chunks) AS has_chunks
            FROM kb_index_state WHERE id = 1
        """)).mappings().first()
    return bool(row and row["has_qa"] and row["has_chunks"]
                and row["fingerprint"] == fingerprint())
