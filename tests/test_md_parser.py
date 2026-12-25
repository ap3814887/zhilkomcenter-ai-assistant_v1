from app.utils.md_parser import parse_md_to_chunks, parse_md_to_qa


def test_parse_md_to_qa_extracts_question_and_answer():
    md = """---
title: Test
---

## QA

### Q: Как передать показания?
A: Через личный кабинет.

### Q: Где оплатить?
A: В банке или онлайн.
"""
    items = parse_md_to_qa("kb.md", md)

    assert len(items) == 2
    assert items[0].question == "Как передать показания?"
    assert "личный кабинет" in items[0].answer


def test_parse_md_to_chunks_uses_answers_for_chunking():
    md = """### Q: Вопрос?
A: Это длинный ответ для нарезки на чанки. """ + ("Очень полезный текст. " * 40)
    chunks = parse_md_to_chunks("kb.md", md, chunk_size=120, chunk_overlap=20)

    assert chunks
    assert all(ch.doc == "kb.md" for ch in chunks)
    assert any("Очень полезный текст" in ch.text for ch in chunks)
