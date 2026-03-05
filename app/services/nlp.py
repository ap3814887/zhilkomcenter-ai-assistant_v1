
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import spacy
import torch
from transformers import AutoTokenizer, AutoModel

from app.core.config import settings


@dataclass(frozen=True)
class NLPInfo:
    tokens: List[str]
    lemmas: List[str]
    pos: List[str]


class NLPService:
    # spaCy: лемматизация и базовый синтаксический разбор
    # Transformers: эмбеддинги для семантического поиска
    def __init__(self) -> None:
        self._nlp = spacy.load(settings.spacy_model)

        self._tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)
        # Убираем предупреждение Transformers про clean_up_tokenization_spaces (оно относится к decode, не к encode)
        # В разных версиях параметр как kwargs в encode может не поддерживаться, поэтому выставляем атрибут напрямую.
        try:
            self._tokenizer.clean_up_tokenization_spaces = False
        except Exception:
            pass
        self._model = AutoModel.from_pretrained(settings.embedding_model)
        self._model.eval()

        self._device = torch.device("cpu")
        self._model.to(self._device)

    def analyze(self, text: str) -> NLPInfo:
        doc = self._nlp(text)
        tokens = [t.text for t in doc if not t.is_space]
        lemmas = [t.lemma_.lower() for t in doc if not t.is_space and not t.is_punct]
        pos = [t.pos_ for t in doc if not t.is_space]
        return NLPInfo(tokens=tokens, lemmas=lemmas, pos=pos)

    def lemmas_string(self, text: str) -> str:
        info = self.analyze(text)
        return " ".join(info.lemmas).strip()

    @torch.no_grad()
    def embed(self, text: str) -> List[float]:
        # Mean pooling sentence embedding
        text = text.strip()
        if not text:
            return [0.0] * 312

        enc = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}

        out = self._model(**enc)
        last = out.last_hidden_state  # [B, T, H]
        mask = enc["attention_mask"].unsqueeze(-1)  # [B, T, 1]

        summed = (last * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        mean = summed / counts

        vec = mean[0].cpu().numpy().astype("float32")
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()


NLP = NLPService
