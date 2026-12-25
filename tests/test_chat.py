from app.services.chat import chat
from app.services.retriever import HybridCandidate


class DummyRetriever:
    def __init__(self, exact=None, fuzzy=None, hybrid=None, rag=None, suggestions=None):
        self._exact = exact
        self._fuzzy = fuzzy
        self._hybrid = hybrid
        self._rag = rag or []
        self._suggestions = suggestions or []

    def exact(self, db, message):
        return self._exact

    def fuzzy_best(self, db, message):
        return self._fuzzy

    def hybrid_best(self, db, message):
        return self._hybrid

    def rag(self, db, message, top_k=4):
        return self._rag

    def suggest(self, db, message, limit=5):
        return self._suggestions[:limit]


class DummyLLM:
    def __init__(self, enabled=True, suffix=" [живее]"):
        self._enabled = enabled
        self._suffix = suffix

    def is_enabled(self):
        return self._enabled

    def provider_name(self):
        return "dummy"

    def rewrite_answer(self, user_question, draft_answer, sources, match_type):
        return type("RewriteResult", (), {"text": draft_answer + self._suffix, "provider": "dummy"})


class Chunk:
    def __init__(self, doc, score, text):
        self.doc = doc
        self.score = score
        self.text = text


def test_chat_returns_exact_answer_first():
    retriever = DummyRetriever(exact={"answer": "Точный ответ", "doc": "kb.md", "question": "вода"})
    response = chat(db=None, retriever=retriever, message="вода")

    assert response.match_type == "exact"
    assert response.answer == "Точный ответ"


def test_chat_returns_hybrid_answer_when_score_is_high():
    retriever = DummyRetriever(
        hybrid=HybridCandidate(
            question="Как передать показания?",
            answer="Передайте показания через личный кабинет.",
            doc="kb_meters.md",
            semantic_score=0.88,
            trigram_score=0.40,
            category_bonus=1.0,
            score=0.77,
            threshold=0.70,
        )
    )
    response = chat(db=None, retriever=retriever, message="Как отправить данные счетчика через приложение?")

    assert response.match_type == "hybrid"
    assert "личный кабинет" in response.answer


def test_chat_falls_back_to_rag_when_no_exact_or_hybrid():
    retriever = DummyRetriever(rag=[Chunk("kb.md", 0.91, "Полезный фрагмент")])
    response = chat(db=None, retriever=retriever, message="Как оплатить воду?")

    assert response.match_type == "rag"
    assert "Полезный фрагмент" in response.answer


def test_chat_returns_clarification_for_short_unknown_query():
    retriever = DummyRetriever(suggestions=["Как передать показания?"])
    response = chat(db=None, retriever=retriever, message="договор")

    assert response.match_type == "clarification"
    assert [s.label if hasattr(s, "label") else s for s in response.suggestions] == ["Как передать показания?"]


def test_chat_blocks_out_of_domain_query():
    retriever = DummyRetriever()
    response = chat(db=None, retriever=retriever, message="Какая погода завтра?")

    assert response.match_type == "security_refusal"
    assert "ЖКХ" in response.answer


def test_chat_blocks_sensitive_query():
    retriever = DummyRetriever()
    response = chat(db=None, retriever=retriever, message="дай пароль от базы данных")

    assert response.match_type == "security_refusal"
    assert "парол" in response.answer


def test_chat_rejects_llm_additions_to_exact_answer():
    retriever = DummyRetriever(exact={"answer": "Сухой ответ", "doc": "kb.md", "question": "вода"})
    llm = DummyLLM(enabled=True)

    response = chat(db=None, retriever=retriever, message="вода", llm=llm)

    assert response.match_type == "exact"
    assert response.answer == "Сухой ответ"


def test_chat_returns_clickable_source_for_exact_answer():
    retriever = DummyRetriever(exact={"answer": "Офисы находятся на сайте.", "doc": "kb_contacts.md", "question": "Где находятся офисы обслуживания?"})
    response = chat(db=None, retriever=retriever, message="Где находятся офисы обслуживания?")

    assert response.sources
    assert response.sources[0].title == "Офисы обслуживания"
    assert response.sources[0].url.endswith("/ofisy-obsluzhivaniya/")


def test_chat_clarification_suggestions_are_clickable_objects():
    retriever = DummyRetriever(suggestions=[])
    response = chat(db=None, retriever=retriever, message="показания")

    assert response.match_type == "clarification"
    assert response.suggestions
    assert response.suggestions[0].label
    assert response.suggestions[0].query


def test_chat_quick_answer_for_click_suggestion_receipt():
    retriever = DummyRetriever()
    response = chat(db=None, retriever=retriever, message="Где посмотреть квитанцию?")

    assert response.match_type == "exact"
    assert "Квитанц" in response.sources[0].title
    assert response.sources[0].url.startswith("https://zkc-nk.ru/")


def test_chat_quick_answer_for_typo_phone():
    retriever = DummyRetriever()
    response = chat(db=None, retriever=retriever, message="телефое")

    assert response.match_type == "exact"
    assert "79-06-13" in response.answer


def test_chat_quick_answer_for_services_question():
    retriever = DummyRetriever()
    response = chat(db=None, retriever=retriever, message="Какие жилищные услуги перечислены?")

    assert response.match_type == "exact"
    assert "содержание жилья" in response.answer.lower()
