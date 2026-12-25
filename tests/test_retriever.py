from app.services.retriever import clean_excerpt, to_pgvector_literal


class FakeNLP:
    def analyze(self, text):
        return type("Info", (), {"tokens": [text], "lemmas": [text.lower()], "pos": ["X"]})

    def is_ready(self):
        return True


def test_to_pgvector_literal_formats_vector():
    value = to_pgvector_literal([0.1, 0.2, 0.3])
    assert value.startswith("[")
    assert value.endswith("]")
    assert "," in value


def test_clean_excerpt_strips_markdown_noise():
    excerpt = clean_excerpt("### Заголовок\n**Важный** текст. Ещё предложение.")
    assert "###" not in excerpt
    assert "**" not in excerpt
    assert "Важный текст." in excerpt
