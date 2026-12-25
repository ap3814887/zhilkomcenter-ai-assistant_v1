from __future__ import annotations

import logging
import time
from typing import List

from app.db.session import ReadSource

from app.core.config import settings
from app.schemas import ChatResponse, SourceItem, SuggestionItem
from app.services.llm import LLMClient, NoopLLMService
from app.services.retriever import Retriever
from app.services.security import check_basic_safety, check_domain
from app.services.source_links import source_for_doc, source_for_category, quick_links
from app.services.quick_answers import find_quick_answer
from app.services.clarification_topics import topic_clarification
from app.services.kb_memory import find_direct_answer, spelling_variant
from app.services.query_scope import asks_where_to_send, scope_clarification, needs_clarification
from app.services.llm import validate_rewrite

logger = logging.getLogger(__name__)


def _maybe_rewrite_with_llm(
    *,
    llm: LLMClient | None,
    user_question: str,
    draft_answer: str,
    sources: List[SourceItem],
    match_type: str,
) -> str:
    """Возвращает исходный ответ при неподтверждённых изменениях LLM."""
    client = llm or NoopLLMService()
    if not client.is_enabled():
        return draft_answer

    try:
        result = client.rewrite_answer(
            user_question=user_question, draft_answer=draft_answer,
            sources=sources, match_type=match_type,
        )
        return validate_rewrite(draft_answer, result.text)
    except Exception:
        logger.warning("LLM unavailable; using KB answer")
        return draft_answer


def _log_result(result: ChatResponse, started: float, llm: LLMClient | None, message: str = "") -> None:
    logger.info(
        "chat handled: match_type=%s duration_ms=%.2f llm_enabled=%s query_length=%s",
        result.match_type,
        (time.perf_counter() - started) * 1000,
        bool(llm and llm.is_enabled()),
        len(message),
    )


def _security_refusal(reason: str) -> str:
    if reason == "too_long":
        return "Запрос слишком длинный. Сократите его и оставьте только суть вопроса по теме ЖКХ."
    if reason == "sensitive_or_forbidden":
        return (
            "Я не могу обрабатывать запросы, связанные с паролями, секретными ключами, "
            "чужими лицевыми счетами или персональными данными. Уточните вопрос без конфиденциальной информации."
        )
    if reason == "out_of_domain":
        return (
            "Запрос не относится к базе знаний ЖКХ. Я могу помочь с вопросами по показаниям счетчиков, "
            "квитанциям, оплате, лицевому счету, контактам, режиму работы, поверке и замене приборов учета."
        )
    return "Запрос не может быть обработан из-за требований безопасности."



def _source_item(doc: str, score: float, excerpt: str) -> SourceItem:
    """Создает источник ответа с публичной ссылкой на раздел сайта."""
    src = source_for_doc(doc, excerpt)
    return SourceItem(
        doc=doc,
        score=score,
        excerpt=excerpt,
        title=src.title,
        url=src.url,
        kind=src.kind,
    )


def _suggestion_items(labels: List[str] | None = None, message: str = "") -> List[SuggestionItem]:
    """Формирует кликабельные кнопки-подсказки.

    Сначала используем похожие вопросы из базы знаний. Если их нет, подбираем
    типовые сценарии по ключевым словам короткого запроса.
    """
    raw = [s.strip() for s in (labels or []) if str(s).strip()]

    if not raw:
        m = (message or "").lower()
        if "показ" in m or "счетчик" in m or "счётчик" in m:
            raw = [
                "Как передать показания?",
                "До какого числа нужно передавать показания?",
                "Что делать, если показания не принимаются?",
            ]
        elif "квитан" in m or "начисл" in m:
            raw = [
                "Где посмотреть квитанцию?",
                "Как проверить начисления?",
                "Что делать при задолженности?",
            ]
        elif "оплат" in m or "плат" in m:
            raw = [
                "Как оплатить услуги?",
                "Что делать, если оплата не прошла?",
                "Где проверить задолженность?",
            ]
        elif "услуг" in m or "жилищ" in m or "коммун" in m:
            raw = [
                "Какие основные услуги оказывает ООО Жилкомцентр?",
                "Какие жилищные услуги перечислены?",
                "Какие коммунальные услуги перечислены?",
            ]
        elif "адрес" in m or "офис" in m or "телеф" in m or "контакт" in m or "график" in m:
            raw = [
                "Где находятся офисы обслуживания?",
                "Какой телефон информационной службы?",
                "Какой график работы офисов?",
            ]
        else:
            raw = [
                "Как передать показания?",
                "Где находятся офисы обслуживания?",
                "Как оплатить услуги?",
                "Где посмотреть квитанцию?",
            ]

    result: List[SuggestionItem] = []
    seen: set[str] = set()
    for label in raw[:5]:
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        src = None
        lower = key
        if any(w in lower for w in ("показ", "счетчик", "счётчик", "поверк")):
            src = source_for_category("meters")
        elif any(w in lower for w in ("офис", "телеф", "адрес", "график", "контакт")):
            src = source_for_category("contacts")
        elif any(w in lower for w in ("квитан", "начисл")):
            src = source_for_category("receipts")
        elif any(w in lower for w in ("оплат", "плат", "задолж")):
            src = source_for_category("payments")
        elif any(w in lower for w in ("услуг", "жилищ", "коммун")):
            src = source_for_category("services")
        result.append(SuggestionItem(label=label, query=label, url=src.url if src else None))
    return result


def _clarification_text(suggestions: List[str] | None = None) -> str:
    base = (
        "Для надежного ответа нужно уточнение. Укажите, пожалуйста, что именно вас интересует: "
        "передача показаний, оплата, квитанция, лицевой счет, контакты организации или поверка счетчика."
    )
    if suggestions:
        return base + "\n\nПохожие вопросы из базы знаний:\n" + "\n".join(f"— {s}" for s in suggestions[:5])
    return base


def chat(db: ReadSource, retriever: Retriever, message: str, llm: LLMClient | None = None,
         *, search_cache=None, index_version=None) -> ChatResponse:
    started = time.perf_counter()
    raw_message = message or ""
    message = raw_message.strip()

    if not message:
        result = ChatResponse(answer="Пустой запрос.", match_type="none", sources=[])
        _log_result(result, started, llm, raw_message)
        return result

    # Публичная справка доступна без передачи секретов и личных данных.
    guard = check_basic_safety(message)
    if not guard.allowed:
        result = ChatResponse(answer=_security_refusal(guard.reason), match_type="security_refusal", sources=[])
        _log_result(result, started, llm, raw_message)
        return result
    message = guard.safe_message

    clarification = scope_clarification(message)
    if clarification:
        result = ChatResponse(answer=clarification, match_type="clarification", sources=[])
        _log_result(result, started, llm, raw_message)
        return result

    # Прямое совпадение допускается только для полного нормализованного вопроса.
    direct = find_direct_answer(message)
    if direct is not None:
        sources = [_source_item(direct.doc, round(direct.score, 4), direct.question)]
        answer = _maybe_rewrite_with_llm(
            llm=llm,
            user_question=message,
            draft_answer=direct.answer,
            sources=sources,
            match_type="exact",
        )
        result = ChatResponse(answer=answer, match_type="exact", sources=sources)
        _log_result(result, started, llm, raw_message)
        return result

    # 2) Точный поиск в PostgreSQL по нормализованному вопросу.
    exact = retriever.exact(db, message)
    if exact is not None:
        sources = [_source_item(exact["doc"], 1.0, exact["question"])]
        answer = _maybe_rewrite_with_llm(
            llm=llm,
            user_question=message,
            draft_answer=exact["answer"],
            sources=sources,
            match_type="exact",
        )
        result = ChatResponse(answer=answer, match_type="exact", sources=sources)
        _log_result(result, started, llm, raw_message)
        return result


    # Строгое совпадение и явные алиасы имеют приоритет над исправлением опечатки.
    quick = find_quick_answer(message)
    match_type = "alias"
    corrected = None
    if quick is None and guard.reason == "public_recovery":
        quick = find_direct_answer("Как восстановить пароль личного кабинета?")
    if quick is None:
        corrected = spelling_variant(message)
        if corrected:
            corrected_guard = check_basic_safety(corrected)
            if not corrected_guard.allowed:
                result = ChatResponse(answer=_security_refusal(corrected_guard.reason), match_type="security_refusal")
                _log_result(result, started, llm, raw_message)
                return result
            clarification = scope_clarification(corrected)
            if clarification:
                result = ChatResponse(answer=clarification, match_type="clarification")
                _log_result(result, started, llm, raw_message)
                return result
            quick = find_direct_answer(corrected)
            match_type = "fuzzy"
    if quick is not None:
        sources = [_source_item(quick.doc, quick.score, quick.question)]
        answer = _maybe_rewrite_with_llm(
            llm=llm, user_question=message, draft_answer=quick.answer,
            sources=sources, match_type=match_type,
        )
        result = ChatResponse(answer=answer, match_type=match_type, sources=sources)
        _log_result(result, started, llm, raw_message)
        return result

    if asks_where_to_send(message):
        choices = ["Как передать показания?", "Как подать документы при смене собственника?",
                   "Как отправить обращение онлайн?"]
        result = ChatResponse(
            answer="Что вы хотите отправить — показания, документы или обращение в Жилкомцентр?",
            match_type="clarification", suggestions=_suggestion_items(choices),
        )
        _log_result(result, started, llm, raw_message)
        return result

    topic = topic_clarification(message)
    if topic is not None:
        prompt, questions = topic
        result = ChatResponse(
            answer=prompt, match_type="clarification", suggestions=_suggestion_items(questions),
        )
        _log_result(result, started, llm, raw_message)
        return result

    domain_guard = check_domain(message)
    if not domain_guard.allowed and not (corrected and check_domain(corrected).allowed):
        result = ChatResponse(answer=_security_refusal(domain_guard.reason), match_type="security_refusal", sources=[])
        _log_result(result, started, llm, raw_message)
        return result

    if search_cache is not None and search_cache.capacity and index_version and not (llm and llm.is_enabled()):
        key = search_cache.key(index_version, message)
        result = search_cache.resolve(key, lambda: _search(db, retriever, message, corrected, llm))
    else:
        result = _search(db, retriever, message, corrected, llm)
    _log_result(result, started, llm, raw_message)
    return result


def _search(db, retriever, message, corrected, llm):
    # Модификация 4 семестра: гибридная оценка релевантности Q/A.
    # Используются семантическая близость, trigram-сходство и тематический бонус.
    hybrid = retriever.hybrid_best(db, message)
    if hybrid is not None:
        sources = [
            _source_item(
                hybrid.doc,
                round(hybrid.score, 4),
                hybrid.question,
            )
        ]

        if hybrid.accepts(message):
            answer = _maybe_rewrite_with_llm(
                llm=llm,
                user_question=message,
                draft_answer=hybrid.answer,
                sources=sources,
                match_type="hybrid",
            )
            result = ChatResponse(answer=answer, match_type="hybrid", sources=sources)
            return result

        if hybrid.score >= float(settings.hybrid_maybe_threshold):
            suggestions_raw = retriever.suggest(db, message, limit=5)
            choices = [hybrid.question]
            if hybrid.second_score is not None and hybrid.second_score >= settings.hybrid_maybe_threshold:
                choices.append(hybrid.second_question)
            suggestions = _suggestion_items(list(dict.fromkeys((suggestions_raw or []) + choices)), message)
            result = ChatResponse(
                answer=_clarification_text([s.label for s in suggestions]),
                match_type="clarification", sources=[], suggestions=suggestions,
            )
            return result


    chunks = retriever.rag(db, message, top_k=settings.top_k)
    chunks = [ch for ch in chunks if not needs_clarification(message, "", ch.text)
              and not (corrected and needs_clarification(corrected, "", ch.text))]

    if not chunks:
        suggestions_raw = retriever.suggest(db, message, limit=5)
        suggestions = _suggestion_items(suggestions_raw, message)
        # Для коротких и неполных запросов возвращаем не общий отказ, а уточняющий вопрос.
        if len(message.split()) <= int(settings.short_query_tokens):
            result = ChatResponse(
                answer=_clarification_text([s.label for s in suggestions]),
                match_type="clarification",
                sources=[],
                suggestions=suggestions,
            )
        else:
            result = ChatResponse(
                answer=(
                    "Точного ответа в справке не найдено. "
                    "Попробуйте переформулировать вопрос или уточнить детали."
                ),
                match_type="no_answer",
                sources=[],
                suggestions=suggestions,
            )
        return result

    answer_blocks = []
    sources: List[SourceItem] = []
    for ch in chunks[:2]:
        txt = ch.text.strip()
        if len(txt) > 800:
            txt = txt[:800].rstrip() + "…"
        answer_blocks.append(f"— ({ch.doc})\n{txt}")
        sources.append(
            _source_item(
                ch.doc,
                round(ch.score, 4),
                (ch.text[:400].rstrip() + "…") if len(ch.text) > 400 else ch.text,
            )
        )

    draft_answer = "Нашёл релевантные фрагменты в базе знаний:\n\n" + "\n\n".join(answer_blocks)
    answer = _maybe_rewrite_with_llm(
        llm=llm,
        user_question=message,
        draft_answer=draft_answer,
        sources=sources,
        match_type="rag",
    )
    result = ChatResponse(answer=answer, match_type="rag", sources=sources)
    return result
