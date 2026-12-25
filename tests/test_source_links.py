from app.services.source_links import source_for_doc


def test_source_for_doc_maps_contacts_to_site_section():
    src = source_for_doc("kb_contacts.md")
    assert src.title == "Офисы обслуживания"
    assert src.url == "https://zkc-nk.ru/ofisy-obsluzhivaniya/"


def test_source_for_unknown_doc_uses_safe_site_search():
    src = source_for_doc("unknown.md")
    assert src.title == "Поиск по сайту"
    assert src.url.startswith("https://zkc-nk.ru/poisk/?q=")


def test_announcement_year_is_not_mistaken_for_meter_deadline():
    src = source_for_doc("kb_receipts.md", "С 01.10.2025 начисления изменились — что это значит?")
    assert src.url.endswith("/novosti/72047/")


def test_unrelated_numeric_excerpt_does_not_select_deadline():
    src = source_for_doc("kb_contacts.md", "Телефон [cos=0.925]")
    assert src.url.endswith("/ofisy-obsluzhivaniya/")
