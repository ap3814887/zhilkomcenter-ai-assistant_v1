"""Тематические формулировки указывают на существующие вопросы Markdown-базы."""
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from app.services.kb_memory import find_direct_answer, load_direct_qa, normalize_question


CATALOG = Path(__file__).resolve().parents[1] / "data" / "aliases"


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Повтор названия карточки: {key}")
        result[key] = value
    return result


def load_aliases(directory: Path) -> dict[str, str]:
    mapping = {}
    for path in sorted(directory.glob("*.json")):
        try:
            groups = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
            if not isinstance(groups, dict) or not groups:
                raise ValueError("Ожидается словарь вопросов")
            for target, variants in groups.items():
                if not target.strip() or not isinstance(variants, list) or not variants:
                    raise ValueError(f"Нужны вопрос и список формулировок: {target}")
                for variant in variants:
                    if not isinstance(variant, str) or not (key := normalize_question(variant)):
                        raise ValueError(f"Пустая или некорректная формулировка: {target}")
                    if key in mapping:
                        raise ValueError(f"Повтор нормализованной формулировки: {variant}")
                    mapping[key] = target
        except ValueError as err:
            raise ValueError(f"{path.name}: {err}") from err
    if not mapping:
        raise ValueError(f"Каталог формулировок пуст: {directory}")
    return mapping


def missing_alias_targets() -> list[str]:
    known = {card.question for card in load_direct_qa()}
    return sorted(set(ALIASES.values()) - known)


def word_trigrams(text: str) -> frozenset[str]:
    """Триграммы слов с двумя начальными и одним конечным пробелом."""
    grams = set()
    for word in normalize_question(text).split():
        padded = f"  {word} "
        grams.update(padded[i:i + 3] for i in range(len(padded) - 2))
    return frozenset(grams)


ALIASES = load_aliases(CATALOG)
def _alias_index(aliases):
    bits = {}
    variants = []
    for alias, target in aliases.items():
        if " " not in alias or alias == normalize_question(target):
            continue
        grams = word_trigrams(alias)
        mask = 0
        for gram in grams:
            if gram not in bits:
                bits[gram] = 1 << len(bits)
            mask |= bits[gram]
        variants.append((alias, target, mask, len(grams)))
    return bits, variants


_GRAM_BITS, _VARIANTS = _alias_index(ALIASES)

_POLITE = re.compile(r"^(?:(?:здравствуйте|скажите|подскажите|пожалуйста) )+| пожалуйста$")


def find_quick_answer(message: str):
    key = normalize_question(message)
    target = ALIASES.get(key)
    if target is None:
        stripped = _POLITE.sub("", key)
        if stripped != key:
            direct = find_direct_answer(stripped)
            if direct:
                return direct
            target = ALIASES.get(stripped)
    return find_direct_answer(target) if target else None


@lru_cache(maxsize=8)
def _canonical_keys(questions):
    return frozenset(normalize_question(question) for question in questions)


def alias_trigram_scores(message: str, questions) -> dict[str, float]:
    """Лучшее строковое совпадение среди вариантов каждого вопроса-кандидата."""
    key = normalize_question(message)
    if " " not in key:
        return {}
    grams = word_trigrams(key)
    query_mask = 0
    for gram in grams:
        query_mask |= _GRAM_BITS.get(gram, 0)
    targets = frozenset(questions)
    canonical = _canonical_keys(targets)
    best = defaultdict(float)
    for alias, target, mask, size in _VARIANTS:
        if target not in targets or alias in canonical:
            continue
        common = (query_mask & mask).bit_count()
        union = len(grams) + size - common
        best[target] = max(best[target], common / union)
    return dict(best)
