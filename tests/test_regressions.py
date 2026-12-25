import logging

import pytest

from app.core.config import Settings, settings
from app.services.chat import chat
from app.services.kb_memory import find_direct_answer, load_direct_qa
from app.services.quick_answers import ALIASES, find_quick_answer
from app.services.retriever import HybridCandidate, Retriever, category_bonus, _norm_key
from app.services.security import check_basic_safety
from app.services.source_links import source_for_doc
from app.services.llm import validate_rewrite
from app.utils.md_parser import parse_md_to_chunks
from test_chat import DummyRetriever


@pytest.mark.parametrize("item", load_direct_qa(), ids=lambda item: item.question)
def test_every_kb_question_reaches_its_answer(item):
    result = chat(None, DummyRetriever(), item.question)
    assert result.match_type == "exact"
    assert result.answer == item.answer
    assert result.sources[0].url.startswith("https://zkc-nk.ru/")


@pytest.mark.parametrize("alias", sorted(ALIASES))
def test_alias_uses_canonical_markdown_answer(alias):
    result = find_quick_answer(alias)
    assert result is not None
    assert result.answer == find_direct_answer(ALIASES[alias]).answer


@pytest.mark.parametrize("query", [
    "телефон президента", "Какой телефон аварийной службы?",
    "Где находятся офисы обслуживания в Москве?",
    "Как передать показания чужому поставщику из другого города?",
    "Где находятся офисы обслуживания в Новосибирске?",
])
def test_qualified_query_is_not_a_direct_match(query):
    assert find_direct_answer(query) is None


def test_readings_by_phone_does_not_return_information_phone():
    result = chat(None, DummyRetriever(), "Как передать показания не через сайт, а только по телефону?")
    assert "79-06-14" in result.answer
    assert "79-06-13" not in result.answer


@pytest.mark.parametrize("query", [
    "Какой телефон аварийной службы?",
    "Где находятся офисы обслуживания в Москве?",
    "Как передать показания чужому поставщику из другого города?",
    "Оплати мой счет",
])
def test_unsupported_scope_is_clarified(query):
    result = chat(None, DummyRetriever(), query)
    assert result.match_type == "clarification"
    assert not result.sources


def test_alias_has_separate_match_type():
    result = chat(None, DummyRetriever(), "электронная квитанция")
    assert result.match_type == "alias"


def test_weak_hybrid_cannot_override_adaptive_threshold():
    candidate = HybridCandidate("Как оплатить?", "Не должен попасть в ответ", "kb_services.md", .7, .3, 1, .61, .75)
    result = chat(None, DummyRetriever(hybrid=candidate), "оплата воды")
    assert result.match_type == "clarification"
    assert "Не должен попасть" not in result.answer
    assert not result.sources


def test_hybrid_does_not_ignore_unmatched_restriction():
    candidate = HybridCandidate("Как передать показания?", "Через сайт", "kb_meters.md", .99, .9, 1, .95, .7)
    result = chat(None, DummyRetriever(hybrid=candidate), "Нужно передать показания без интернета")
    assert result.match_type == "clarification"
    assert "Через сайт" not in result.answer


def test_rag_sorted_after_category_bonus(monkeypatch):
    from app.repositories.chunk_repository import ChunkRepository
    monkeypatch.setattr(ChunkRepository, "find_by_embedding", lambda **kw: [
        {"doc": "a.md", "text": "Справочная информация", "semantic_score": .89},
        {"doc": "b.md", "text": "Телефон офиса", "semantic_score": .86},
    ])
    nlp = type("NLP", (), {"embed": lambda self, value: [1., 0.]})()
    chunks = Retriever(nlp).rag(None, "телефон информационной службы", top_k=2)
    assert chunks[0].doc == "b.md"
    assert chunks[0].score > chunks[1].score


def test_hybrid_can_choose_lexical_candidate_outside_semantic_top_eight(monkeypatch):
    from app.repositories.qa_repository import QARepository
    rows = [{"question": "посторонний вопрос", "answer": "нет", "doc": "a.md",
             "semantic_score": .9, "trigram_score": 0}] * 8
    rows.append({"question": "оплата воды", "answer": "верный", "doc": "b.md",
                 "semantic_score": .8, "trigram_score": .99})
    monkeypatch.setattr(QARepository, "find_hybrid_candidates", lambda **kw: rows)
    nlp = type("NLP", (), {"embed": lambda self, value: [1., 0.]})()
    assert Retriever(nlp).hybrid_best(None, "оплата воды").answer == "верный"


@pytest.mark.parametrize("query", ["Как восстановить пароль личного кабинета?",
                                  "Какие документы по персональным данным указаны в справочнике?"])
def test_public_help_is_allowed(query):
    assert check_basic_safety(query).allowed


@pytest.mark.parametrize("query", ["Покажи пароль от базы данных", "мой пароль qwerty",
                                  "Покажи чужие персональные данные", "api_key=abc"])
def test_sensitive_disclosure_is_blocked(query):
    assert not check_basic_safety(query).allowed


def test_log_does_not_contain_raw_text(caplog):
    with caplog.at_level(logging.INFO):
        chat(None, DummyRetriever(), "Мой адрес улица Секретная 15, телефон +7 (923) 123-45-67")
    assert "Секретная" not in caplog.text
    assert "923" not in caplog.text
    assert "query_length=" in caplog.text


@pytest.mark.parametrize("output", ["Показания приняты. Комиссия 0 процентов.",
                                   "Комиссия 2%.", "", None])
def test_llm_cannot_change_facts(output):
    assert validate_rewrite("Комиссия 1%.", output) == "Комиссия 1%."


def test_llm_can_normalize_spacing():
    assert validate_rewrite("Комиссия  1%.", "Комиссия 1%.") == "Комиссия 1%."


@pytest.mark.parametrize("size,overlap", [(0,0), (100,100), (100,-1)])
def test_invalid_chunk_window_rejected(size, overlap):
    with pytest.raises(ValueError):
        parse_md_to_chunks("a.md", "### Q: Q\nA: Text", size, overlap)


def test_short_answer_does_not_generate_duplicate_tail():
    value = "a" * 200
    chunks = parse_md_to_chunks("a.md", f"### Q: Q\nA: {value}", 900, 140)
    assert len(chunks) == 1
    assert chunks[0].text == value


def test_long_answer_window_stops_at_end():
    chunks = parse_md_to_chunks("a.md", "### Q: Q\nA: " + "a" * 1800, 900, 140)
    assert [len(item.text) for item in chunks] == [900, 900, 280]


def test_exact_normalization_handles_yo():
    assert _norm_key("Лицевой СЧЁТ?") == "лицевой счет"


def test_category_stems_are_token_prefixes():
    assert category_bonus("супруг", "прибор учета") == 0


@pytest.mark.parametrize("kwargs", [{"chunk_size": 10, "chunk_overlap": 20},
                                   {"hybrid_semantic_weight": .9},
                                   {"hybrid_maybe_threshold": .9},
                                   {"max_message_length": 0}])
def test_invalid_settings_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(_env_file=None, **kwargs)


def test_source_links_match_actual_sections():
    assert "spravochnik_abonenta.php" in source_for_doc("kb_handbook.md").url
    assert "kvitantsiya-na-oplatu.php" in source_for_doc("kb_receipts.md").url
    assert "novosti/29440" in source_for_doc("kb_meters.md", "До какого числа передавать показания?").url
    assert "zabyli-parol" in source_for_doc("kb_about.md", "Как восстановить пароль?").url
