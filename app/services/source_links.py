from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote_plus

SITE_BASE_URL = "https://zkc-nk.ru"


@dataclass(frozen=True)
class SourceLink:
    """Описание публичного источника ответа на сайте организации."""

    title: str
    url: str
    kind: str = "site_section"


DOC_SOURCE_MAP: dict[str, SourceLink] = {
    "kb_meters.md": SourceLink(
        title="Передать показания",
        url=f"{SITE_BASE_URL}/#input_ppu",
    ),
    "kb_contacts.md": SourceLink(
        title="Офисы обслуживания",
        url=f"{SITE_BASE_URL}/ofisy-obsluzhivaniya/",
    ),
    "kb_receipts.md": SourceLink(
        title="Квитанции и начисления",
        # На сайте платежные документы связаны с разделом «Платежи».
        url=f"{SITE_BASE_URL}/platezhi/kvitantsiya-na-oplatu.php",
    ),
    "kb_services.md": SourceLink(
        title="Услуги и процедуры",
        url=f"{SITE_BASE_URL}/obshchaya-informatsiya/uslugi-i-protsedury.php",
    ),
    "kb_about.md": SourceLink(
        title="Главная страница ООО «Жилкомцентр»",
        url=f"{SITE_BASE_URL}/",
    ),
    "kb_handbook.md": SourceLink(
        title="Справочник абонента",
        url=f"{SITE_BASE_URL}/obshchaya-informatsiya/spravochnik_abonenta.php",
    ),
}


CATEGORY_SOURCE_MAP: dict[str, SourceLink] = {
    "meters": DOC_SOURCE_MAP["kb_meters.md"],
    "contacts": DOC_SOURCE_MAP["kb_contacts.md"],
    "receipts": DOC_SOURCE_MAP["kb_receipts.md"],
    "payments": SourceLink(
        title="Оплата услуг",
        url=f"{SITE_BASE_URL}/platezhi/oplata-uslug.php",
    ),
    "account": SourceLink(
        title="Лицевой счёт",
        url=f"{SITE_BASE_URL}/scheta/sostoyanie-scheta.php",
    ),
    "services": DOC_SOURCE_MAP["kb_services.md"],
    "about": DOC_SOURCE_MAP["kb_about.md"],
}


def source_for_doc(doc: str | None, question: str = "") -> SourceLink:
    """Возвращает публичную ссылку на раздел сайта для документа базы знаний.

    Если точного соответствия нет, формируется безопасная ссылка на поиск
    по сайту, а не на внутренний файл базы знаний.
    """

    q = question.lower().replace("ё", "е")
    if "парол" in q:
        return SourceLink("Восстановление пароля", f"{SITE_BASE_URL}/zabyli-parol/?forgot_password=yes")
    if "какого числа" in q or "срок передачи" in q or "до 25 числа" in q:
        return SourceLink("Срок передачи показаний: объявление от 30.12.2020", f"{SITE_BASE_URL}/novosti/29440/")
    if "2025" in q or "единый лицевой" in q:
        return SourceLink("Объявление для абонентов Кузнецкой ТЭЦ от 13.10.2025", f"{SITE_BASE_URL}/novosti/72047/")
    if any(term in q for term in ("электронн", "бумажн", "подписк")):
        return DOC_SOURCE_MAP["kb_handbook.md"]
    if "показан" in q and any(term in q for term in ("телефон", "способ", "часто")):
        return DOC_SOURCE_MAP["kb_handbook.md"]
    if any(term in q for term in ("комисси", "оплат", "возврат", "реквизит")):
        return DOC_SOURCE_MAP["kb_services.md"]
    doc_name = (doc or "").strip()
    if doc_name in DOC_SOURCE_MAP:
        return DOC_SOURCE_MAP[doc_name]

    query = doc_name.replace(".md", "").replace("kb_", "").replace("_", " ") or "Жилкомцентр"
    return SourceLink(
        title="Поиск по сайту",
        url=f"{SITE_BASE_URL}/poisk/?q={quote_plus(query)}",
        kind="site_search",
    )


def source_for_category(category: str | None) -> SourceLink:
    cat = (category or "").strip().lower()
    return CATEGORY_SOURCE_MAP.get(cat, DOC_SOURCE_MAP["kb_about.md"])


def quick_links() -> list[SourceLink]:
    """Базовые быстрые разделы для приветствия и технической документации."""

    return [
        DOC_SOURCE_MAP["kb_meters.md"],
        DOC_SOURCE_MAP["kb_contacts.md"],
        CATEGORY_SOURCE_MAP["payments"],
        DOC_SOURCE_MAP["kb_receipts.md"],
        DOC_SOURCE_MAP["kb_services.md"],
    ]
