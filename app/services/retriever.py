from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, TYPE_CHECKING

from app.db.session import ReadSource

from app.repositories.chunk_repository import ChunkRepository
from app.repositories.qa_repository import QARepository

from app.core.config import settings
from app.services.kb_memory import spelling_variant
from app.services.quick_answers import alias_trigram_scores
from app.services.query_scope import needs_clarification

if TYPE_CHECKING:
    from app.services.nlp import NLPService


@dataclass
class RetrievedChunk:
    doc: str
    score: float
    text: str


@dataclass
class HybridCandidate:
    question: str
    answer: str
    doc: str
    semantic_score: float
    trigram_score: float
    category_bonus: float
    score: float
    threshold: float
    lexical_query: str = ""
    second_question: str = ""
    second_score: float | None = None

    def accepts(self, message: str, threshold: float | None = None) -> bool:
        cutoff = self.threshold if threshold is None else threshold
        if self.score < cutoff:
            return False
        if (self.second_score is not None and self.second_score >= cutoff
                and len(_tokens(message)) <= settings.short_query_tokens):
            return False
        return not any(needs_clarification(q, self.question, self.answer)
                       for q in (message, self.lexical_query) if q)


def to_pgvector_literal(v: List[float]) -> str:
    # pgvector принимает литерал вида: '[0.1,0.2,...]'
    return '[' + ','.join(f'{x:.8f}' for x in v) + ']'


def clean_excerpt(text: str, max_sentences: int = 2, max_chars: int = 380) -> str:
    """Делаем «человеческую» выжимку из чанка: без обрывков слов/строк."""
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"#+\s*", "", t)
    t = re.sub(r"\*\*", "", t)
    t = re.sub(r"[_`]", "", t)
    t = re.sub(r"\s+", " ", t).strip()

    parts = re.split(r"(?<=[\.!\?])\s+", t)
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return (t[:max_chars] + "…") if len(t) > max_chars else t

    out = " ".join(parts[:max_sentences]).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0] + "…"
    return out


def _norm_key(s: str) -> str:
    """Нормализация строки для строгого, но устойчивого сравнения вопросов."""
    s = (s or "").lower().replace("ё", "е")
    s = re.sub(r"[^0-9a-zа-яё]+", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokens(text_value: str) -> list[str]:
    return [t for t in _norm_key(text_value).split() if t]


CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "meters": ("показ", "показан", "счетчик", "счётчик", "счетч", "счётч", "прибор", "учет", "учёт", "поверк", "замен", "пломб", "пу", "хвс", "гвс"),
    "payments": ("оплат", "оплач", "платеж", "платёж", "квитан", "начисл", "долг", "задолж", "перерас", "перерасч", "комисс"),
    "account": ("лицев", "счет", "счёт", "абонент", "собственник", "зарегистр"),
    "contacts": ("телеф", "адрес", "контакт", "режим", "график", "прием", "приём", "офис", "обслуж"),
    "services": ("услуг", "услуга", "жилищ", "коммун", "заяв", "авар", "отключ", "водоснаб", "водоотвед", "канализац", "содержание", "ремонт", "мусор", "лифт", "капитальный"),
}


_CATEGORY_PREFIXES = {name: tuple(_norm_key(stem) for stem in stems)
                      for name, stems in CATEGORY_KEYWORDS.items()}


def _categories(value: str) -> frozenset[str]:
    tokens = _tokens(value)
    return frozenset(name for name, prefixes in _CATEGORY_PREFIXES.items()
                     if any(token.startswith(prefixes) for token in tokens))


# Сохраняем производные признаки только для текстов базы знаний.
_answer_key = lru_cache(maxsize=512)(_norm_key)
_card_categories = lru_cache(maxsize=1024)(_categories)


def _category_overlap(query_categories: frozenset[str], candidate_text: str) -> float:
    if not query_categories:
        return 0.0
    return len(query_categories & _card_categories(candidate_text)) / len(query_categories)


def category_bonus(query: str, candidate_text: str, doc: str = "") -> float:
    """Доля категорий запроса, найденных в тексте кандидата."""
    return _category_overlap(_categories(query), candidate_text)


def adaptive_threshold(message: str, base_threshold: float) -> float:
    """Повышает порог для коротких/неполных запросов."""
    if not settings.adaptive_threshold_enabled:
        return float(base_threshold)
    tok_count = len(_tokens(message))
    if tok_count <= int(settings.short_query_tokens):
        return min(0.95, float(base_threshold) + float(settings.short_query_threshold_bonus))
    return float(base_threshold)


def asks_meter_deadline(text: str) -> bool:
    """Срок подачи показаний, включая формулировки о последнем дне месяца."""
    value = _norm_key(text)
    has_meter = re.search(r"\b(?:показан|водомер|счетчик|прибор)", value)
    has_deadline = re.search(
        r"\b(?:до (?:какого|какой)|крайн\w* (?:срок|дат)|последн\w* (?:день|дат)|"
        r"срок\w* (?:сдач|подач|передач)|когда (?:заканчива|заверша))", value)
    missed = re.search(r"\b(?:пропус|опозд|просроч|забыл|истек|прош[её]л|не успел)", value)
    return bool(has_meter and has_deadline and not missed)


@dataclass
class _ScoredCards:
    db: ReadSource
    query: str
    rows: list[dict]
    aliases: dict[str, float]


class Retriever:
    def __init__(self, nlp: "NLPService", *, reuse_vector: bool = False):
        # Передаём NLP сервис явно, без скрытых alias/магии импорта.
        self._nlp = nlp
        self._reuse_candidates = reuse_vector
        self._scored_cards: _ScoredCards | None = None

        if reuse_vector:
            encode_query = getattr(nlp, "embed_query", nlp.embed)
            self._embed = lru_cache(maxsize=1)(encode_query)
        else:
            self._embed = nlp.embed

    def for_request(self) -> "Retriever":
        return Retriever(self._nlp, reuse_vector=True)

    # Даём безопасный доступ к NLP через метод, чтобы роуты не лезли в приватное поле _nlp.
    def analyze_text(self, text_value: str):
        return self._nlp.analyze(text_value)

    # Отдельный метод нужен для healthcheck: можно проверить, что эмбеддинги реально считаются.
    def models_ready(self) -> bool:
        return self._nlp.is_ready()

    def exact(self, db: ReadSource, message: str) -> Optional[dict]:
        qn = _norm_key(message)
        # Доступ к БД вынесен в DAO/repository-слой. Запрос параметризован.
        return QARepository.find_exact_by_normalized_question(db, qn)

    def fuzzy_best(self, db: ReadSource, message: str) -> Optional[dict]:
        qemb = self._embed(message)
        row = QARepository.find_best_by_embedding(db, to_pgvector_literal(qemb))
        if not row:
            return None
        return {
            "question": row["question"],
            "answer": row["answer"],
            "doc": row["doc"],
            "score": float(row["score"]),
        }

    def hybrid_best(self, db: ReadSource, message: str, limit: int = 8) -> Optional[HybridCandidate]:
        """Гибридное ранжирование кандидатов Q/A.

        Итоговая оценка:
        Score = alpha * cosine + beta * trigram + gamma * category_bonus.
        Так модель учитывает не только семантическую близость эмбеддингов,
        но и буквальное сходство формулировок + тематическую категорию.
        """
        qemb = self._embed(message)
        lexical_query = spelling_variant(message) or message
        # Разметка лемм доступна у штатного NLPService. Провайдер только с эмбеддингами
        # может использовать строковую часть по исходным словам.
        lemmatize = getattr(self._nlp, "lemmas_string", None)
        if self._reuse_candidates:
            lemmatize = getattr(self._nlp, "query_lemmas", lemmatize)
        query_lemmas = lemmatize(lexical_query) if lemmatize else ""
        rows = QARepository.find_hybrid_candidates(
            db=db,
            query_embedding=to_pgvector_literal(qemb),
            query_text=lexical_query,
            query_lemmas=query_lemmas,
            limit=limit,
        )
        alias_scores = alias_trigram_scores(lexical_query, (row["question"] for row in rows)) if rows else {}
        if self._reuse_candidates:
            self._scored_cards = _ScoredCards(db, message, rows, alias_scores)
        if not rows:
            return None
        candidates = []
        base_threshold = adaptive_threshold(message, float(settings.hybrid_answer_threshold))
        query_categories = _categories(lexical_query)
        for r in rows:
            sem = float(r.get("semantic_score") or 0.0)
            tri = max(float(r.get("trigram_score") or 0.0), alias_scores.get(r["question"], 0.0))
            cat = _category_overlap(query_categories, str(r["question"]))
            score = (
                float(settings.hybrid_semantic_weight) * sem
                + float(settings.hybrid_trigram_weight) * tri
                + float(settings.hybrid_category_weight) * cat
            )
            candidate = HybridCandidate(
                question=r["question"],
                answer=r["answer"],
                doc=r["doc"],
                semantic_score=sem,
                trigram_score=tri,
                category_bonus=cat,
                score=score,
                threshold=base_threshold,
                lexical_query=lexical_query,
            )
            candidates.append(candidate)

        candidates.sort(key=lambda item: item.score, reverse=True)
        best = candidates[0]
        answer_key = _answer_key(best.answer)
        for candidate in candidates[1:]:
            if _answer_key(candidate.answer) != answer_key:
                best.second_question = candidate.question
                best.second_score = candidate.score
                break
        return best

    def fuzzy(self, db: ReadSource, message: str) -> Optional[dict]:
        row = self.fuzzy_best(db, message)
        if not row:
            return None
        if float(row["score"]) < float(settings.min_sim):
            return None
        return row

    def rag(self, db: ReadSource, message: str, top_k: int = 4) -> List[RetrievedChunk]:
        if top_k < 1:
            return []
        qemb = self._embed(message)
        rows = ChunkRepository.find_by_embedding(
            db=db,
            query_embedding=to_pgvector_literal(qemb),
            limit=None,
        )

        filtered = []
        threshold = adaptive_threshold(message, float(settings.rag_min_score))
        query_categories = _categories(message)
        for r in rows:
            sem = float(r.get("semantic_score", 0.0))
            cat = _category_overlap(query_categories, str(r["text"]))
            score = min(1.0, sem + float(settings.hybrid_category_weight) * cat)
            if score >= threshold:
                filtered.append((r, score))

        result = []
        seen = set()
        for row, score in sorted(filtered, key=lambda item: item[1], reverse=True):
            excerpt = clean_excerpt(row["text"])
            key = (row["doc"], excerpt)
            if key in seen:
                continue
            seen.add(key)
            result.append(RetrievedChunk(doc=row["doc"], score=float(score), text=excerpt))
            if len(result) >= top_k:
                break
        return result

    def suggest(self, db: ReadSource, query: str, limit: int = 5) -> List[str]:
        """Ранжирует действующие карточки по смыслу, формулировке и теме."""
        if limit < 1:
            return []
        prepared = self._scored_cards
        if prepared is not None and prepared.db is db and prepared.query == query:
            rows, aliases = prepared.rows, prepared.aliases
        else:
            lexical_query = spelling_variant(query) or query
            rows = QARepository.find_hybrid_candidates(
                db=db, query_embedding=to_pgvector_literal(self._embed(query)),
                query_text=lexical_query, query_lemmas="", limit=limit)
            aliases = alias_trigram_scores(lexical_query, (r["question"] for r in rows))
        ranked = []
        query_categories = _categories(query)
        for row in rows:
            question = row["question"]
            # Подсказки используют близость исходного вопроса, без бонуса за леммы.
            literal = row.get("question_trigram_score", row["trigram_score"])
            lexical = max(float(literal or 0), aliases.get(question, 0))
            semantic = float(row["semantic_score"] or 0)
            topic = _category_overlap(query_categories, question)
            score = (settings.hybrid_semantic_weight * semantic +
                     settings.hybrid_trigram_weight * lexical +
                     settings.hybrid_category_weight * topic)
            if score >= settings.hybrid_maybe_threshold or lexical > 0.20:
                ranked.append((score, question, _answer_key(row["answer"])))
        result = []
        seen = set()
        for score, question, answer in sorted(ranked, key=lambda item: -item[0]):
            if answer in seen:
                continue
            result.append(question)
            seen.add(answer)
            if len(result) == limit:
                break
        # При явном вопросе о сроке поднимаем соответствующее действие
        # только среди уже отобранных тематически близких кнопок.
        if asks_meter_deadline(query):
            result.sort(key=asks_meter_deadline, reverse=True)
        return result
