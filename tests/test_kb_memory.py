from app.services.kb_memory import find_direct_answer, load_direct_qa


def test_direct_kb_answers_all_explicit_questions_from_md():
    items = load_direct_qa()
    assert items
    for item in items:
        found = find_direct_answer(item.question)
        assert found is not None, item.question
        assert found.question
        assert found.answer
        assert found.doc.endswith(".md")


def test_direct_kb_handles_e_yo_and_punctuation():
    found = find_direct_answer("Что можно спросить у ассистента?")
    assert found is not None
    assert found.doc == "kb_about.md"

    found2 = find_direct_answer("Как получить квитанцию в электронном виде?")
    assert found2 is not None
    assert found2.doc == "kb_handbook.md"
