from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from app.core.config import settings


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str = ""
    safe_message: str = ""
    domain_score: float = 0.0


# Прикладной фильтр предметной области ЖКХ.
# Важно: используем не только точные слова, но и основы слов. Это нужно,
# чтобы корректные запросы с разными окончаниями проходили фильтр:
# «квитанцию», «услуги», «жилищные», «телефое» и т.п.
DOMAIN_KEYWORDS: tuple[str, ...] = (
    # общая предметная область
    "жкх", "жилищ", "коммун", "жилкомцентр", "жкц", "ассистент", "помощ", "поддерж", "спрос", "вопрос", "водоканал", "водоснаб", "водоотвед",
    "вода", "вод", "холодн", "горяч", "канализац", "отоплен", "электроэнерг",
    # приборы учета и показания
    "показ", "показан", "счетчик", "счётчик", "счетч", "счётч", "прибор", "учет", "учёт",
    "поверк", "замен", "пломб", "пу", "хвс", "гвс",
    # квитанции, начисления, оплата
    "квитан", "платеж", "платёж", "платежн", "платёжн", "оплат", "заплат", "начисл",
    "задолж", "долг", "перерас", "перерасч", "тариф", "норматив", "комисс",
    # лицевой счет и абонент
    "лицев", "счет", "счёт", "абонент", "собственник", "зарегистр", "персональн",
    # контакты и офисы
    "телеф", "номер", "адрес", "контакт", "режим", "график", "прием", "приём", "офис",
    "обслуж", "информац", "служб", "консультац", "металлургов", "тореза", "новобайдаев",
    "гвардейск", "обнорск",
    # услуги и обращения
    "услуг", "услуга", "обращ", "заяв", "авар", "отключ", "договор", "справ", "сайт",
    "личн", "кабинет", "документ", "заявлен", "форма", "напишите", "почт",
)

SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(re.compile(pattern, re.I) for pattern in (
    r"\b(?:токен\w*|api[-_ ]?key|секрет\w*|ключ\w*\s+доступ\w*)\b",
    r"\bчуж\w*\s+(?:лицев\w*\s+счет\w*|парол\w*|данн\w*)\b",
    r"\b(?:покаж\w*|дай|выдай|узна\w*|получ\w*)\b.{0,40}\b(?:парол\w*|персональн\w*\s+данн\w*|паспортн\w*\s+данн\w*)\b",
    r"\bпарол\w*\s*(?:[:=]|от\s+(?:баз\w*|админ\w*|чуж\w*))",
    r"\b(?:мой|мои)\s+(?:парол\w*|паспорт\w*|персональн\w*\s+данн\w*)\b",
    r"\bпарол\w*\b",
))


def normalize_for_security(text: str) -> str:
    text = (text or "").strip().lower().replace("ё", "е")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def mask_for_logs(text: str, max_chars: int = 80) -> str:
    """Маскирует потенциально чувствительные фрагменты для логов."""
    text = normalize_for_security(text)
    text = re.sub(r"(?:\+?\d[\s()\-]*){6,}", "***", text)
    text = re.sub(r"[\w\.-]+@[\w\.-]+", "***@***", text)
    return (text[:max_chars] + "…") if len(text) > max_chars else text


def domain_score(text: str, keywords: Iterable[str] = DOMAIN_KEYWORDS) -> float:
    t = normalize_for_security(text)
    if not t:
        return 0.0
    hits = 0
    seen: set[str] = set()
    tokens = re.findall(r"[а-яa-z0-9]+", t)
    for kw in keywords:
        k = normalize_for_security(kw)
        if k and any(token.startswith(k) for token in tokens) and k not in seen:
            seen.add(k)
            hits += 1
    if not hits and keywords is DOMAIN_KEYWORDS:
        people = any(token.startswith(("проживающ", "жильц", "жител")) for token in tokens)
        change = any(token.startswith(("измен", "поменя")) for token in tokens)
        if people and change and any(token.startswith(("числ", "количеств")) for token in tokens):
            hits = 1
        if any(token.startswith("площад") for token in tokens) and any(token.startswith("квартир") for token in tokens):
            hits = 1
    # Достаточно одного тематического совпадения, но несколько совпадений повышают уверенность.
    return min(1.0, hits / 2.0)



# Проверяется полное сообщение. Разрешены только просьбы объяснить процедуру восстановления.
_RECOVERY_REQUEST = re.compile(
    r"(?:как\s+)?(восстановить|сбросить|сменить|изменить)\s+пароль"
    r"(?:\s+(?:от\s+)?личного\s+кабинета)?[?.! ]*"
)
_FORGOTTEN_PASSWORD = re.compile(
    r"(?:я\s+)?(?:забыл[аи]?|потерял[аи]?)\s+пароль"
    r"(?:\s+(?:для\s+входа\s+в\s+личный\s+кабинет|от\s+личного\s+кабинета))?"
    r"(?:[.,!? ]+как\s+(?:его\s+)?(?:восстановить|сбросить)(?:\s+его)?)?[?.! ]*"
)


def check_basic_safety(message: str) -> GuardResult:
    """Проверяет длину и запросы на раскрытие конфиденциальных данных."""
    safe = normalize_for_security(message)
    if len(message) > int(settings.max_message_length):
        return GuardResult(
            allowed=False,
            reason="too_long",
            safe_message=safe[: int(settings.max_message_length)],
            domain_score=0.0,
        )

    request = _RECOVERY_REQUEST.fullmatch(safe)
    if request:
        reason = "public_recovery" if request[1] in {"восстановить", "сбросить"} else "ok"
        return GuardResult(True, reason, safe, domain_score(safe))
    if _FORGOTTEN_PASSWORD.fullmatch(safe):
        return GuardResult(True, "public_recovery", safe, domain_score(safe))
    for pattern in SENSITIVE_PATTERNS:
        if pattern.search(safe):
            return GuardResult(
                allowed=False,
                reason="sensitive_or_forbidden",
                safe_message=safe,
                domain_score=domain_score(safe),
            )

    return GuardResult(allowed=True, reason="ok", safe_message=safe, domain_score=domain_score(safe))


def check_domain(message: str) -> GuardResult:
    """Проверяет принадлежность запроса предметной области ЖКХ."""
    safe = normalize_for_security(message)
    score = domain_score(safe)
    if settings.domain_filter_enabled and score < float(settings.domain_min_score):
        return GuardResult(allowed=False, reason="out_of_domain", safe_message=safe, domain_score=score)
    return GuardResult(allowed=True, reason="ok", safe_message=safe, domain_score=score)

def check_message(message: str) -> GuardResult:
    """Полная проверка: безопасность + предметная область.

    Сохранена для совместимости с тестами и внешними вызовами. В основном
    диалоге используется двухшаговая схема: сначала check_basic_safety(),
    затем точный поиск/quick-answers, и только после этого check_domain().
    """
    basic = check_basic_safety(message)
    if not basic.allowed:
        return basic
    return check_domain(basic.safe_message)
