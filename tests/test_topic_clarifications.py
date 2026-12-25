import pytest

from app.core.config import settings
from app.services.chat import chat
from app.services.clarification_topics import topic_clarification
from app.services.kb_memory import find_direct_answer
from test_chat import DummyRetriever


@pytest.mark.parametrize("request_text", [
    "Подскажите, сколько ждать?", "К кому мне обратиться?", "У меня ничего не получается",
    "Сведения поменялись", "По поводу счётчиков", "Вопрос по показаниям",
    "У меня проблема с квитанцией", "Подскажите, пожалуйста, про перерасчёт", "Пакет документов на жильё",
])
def test_questions_without_object_offer_distinct_live_cards(request_text):
    result = chat(None, DummyRetriever(), request_text)
    assert result.match_type == "clarification"
    assert len(result.suggestions) == 3
    answers = set()
    for choice in result.suggestions:
        followup = chat(None, DummyRetriever(), choice.query)
        assert followup.match_type == "exact"
        assert followup.sources[0].url
        assert followup.answer == find_direct_answer(choice.query).answer
        answers.add(followup.answer)
    assert len(answers) == 3


@pytest.mark.parametrize("message", [
    "Сколько времени лететь до Марса?", "Кто принимает решение в шахматной партии?",
    "Почему не получается настроить гитару?", "Хочу изменить данные в авиабилете",
    "Как передать показания только по телефону?", "Квитанции за другого собственника", "Документы на покупку квартиры",
])
def test_explicit_subject_or_qualifier_takes_usual_route(message):
    assert topic_clarification(message) is None


def test_public_topics_do_not_override_safety_or_exact_answers():
    assert chat(None, DummyRetriever(), "Кто принимает пароли от базы данных?").match_type == "security_refusal"
    assert chat(None, DummyRetriever(), "Как передать показания?").match_type == "exact"
    assert chat(None, DummyRetriever(), "Сколько времени лететь до Марса?").match_type == "security_refusal"


def test_incomplete_kb_does_not_offer_unavailable_options(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "kb_dir", str(tmp_path))
    (tmp_path / "test.md").write_text("### Q: Как передать показания?\nA: Заполните форму.", encoding="utf-8")
    assert topic_clarification("Вопрос по показаниям") is None
