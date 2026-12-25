from __future__ import annotations

from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import List

import numpy as np
import spacy
import torch
from transformers import AutoTokenizer, AutoModel

from app.core.config import settings
from app.services.encoder_weights import apply_weights
from app.services.lemma_batch import LemmaBatch
from app.services.query_vectors import QueryVectors


@dataclass(frozen=True)
class NLPInfo:
    tokens: List[str]
    lemmas: List[str]
    pos: List[str]


class NLPService:
    # spaCy: лемматизация и базовый синтаксический разбор
    # Transformers: эмбеддинги для семантического поиска
    def __init__(self) -> None:
        torch.set_num_threads(settings.encoder_cpu_threads)
        self._model_slots = BoundedSemaphore(settings.encoder_parallel_calls)
        self._nlp = spacy.load(settings.spacy_model)

        self._lemma_batch = LemmaBatch(self._lemmas_for_search)

        self._tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model, revision=settings.embedding_revision)
        # Убираем предупреждение Transformers про clean_up_tokenization_spaces.
        try:
            self._tokenizer.clean_up_tokenization_spaces = False
        except Exception:
            pass
        self._model = AutoModel.from_pretrained(settings.embedding_model, revision=settings.embedding_revision, use_safetensors=True)
        apply_weights(self._model)
        self._model.eval()

        self._device = torch.device("cpu")
        self._model.to(self._device)
        if int(self._model.config.hidden_size) != 312:
            raise ValueError("Модель должна возвращать векторы размерности 312")
        self._ready = False
        self._ready = len(self.embed("проверка модели")) == 312
        self._query_vectors = QueryVectors(self.embed, settings.query_vector_cache_size)

    def embed_query(self, text: str) -> List[float]:
        return self._query_vectors.get(text)

    def analyze(self, text: str) -> NLPInfo:
        doc = self._nlp(text)
        tokens = [t.text for t in doc if not t.is_space]
        lemmas = [t.lemma_.lower() for t in doc if not t.is_space and not t.is_punct]
        pos = [t.pos_ for t in doc if not t.is_space]
        return NLPInfo(tokens=tokens, lemmas=lemmas, pos=pos)

    def _lemmas_for_search(self, texts):
        # Сущности стандартной русской модели не участвуют в лемматизации.
        disabled = ["ner"] if settings.spacy_model == "ru_core_news_sm" else []
        for doc in self._nlp.pipe(texts, disable=disabled, batch_size=len(texts)):
            yield " ".join(t.lemma_.lower() for t in doc if not t.is_space and not t.is_punct)

    def query_lemmas(self, text):
        return self._lemma_batch.get(text)

    def lemmas_string(self, text: str) -> str:
        info = self.analyze(text)
        return " ".join(info.lemmas).strip()

    # Простой публичный метод для healthcheck: можно проверить, что модель действительно отвечает.
    def is_ready(self) -> bool:
        return self._ready

    @torch.no_grad()
    def embed(self, text: str) -> List[float]:
        # Mean pooling sentence embedding
        text = text.strip()
        if not text:
            return [0.0] * 312

        with self._model_slots:
            enc = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=256,
                padding=True,
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}

            out = self._model(**enc)
            last = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1)

            summed = (last * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            mean = summed / counts

            vec = mean[0].cpu().numpy().astype("float32")
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec.tolist()
