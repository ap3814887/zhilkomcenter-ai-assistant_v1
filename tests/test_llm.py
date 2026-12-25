from app.services.llm import NoopLLMService


def test_noop_llm_returns_original_answer():
    service = NoopLLMService()
    result = service.rewrite_answer(
        user_question="Как оплатить?",
        draft_answer="Оплатить можно в личном кабинете.",
        sources=[],
        match_type="exact",
    )

    assert result.text == "Оплатить можно в личном кабинете."
    assert result.provider == "disabled"
