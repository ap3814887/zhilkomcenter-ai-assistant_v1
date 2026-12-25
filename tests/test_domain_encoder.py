from app.core.config import settings
from app.services.kb_version import fingerprint
from app.services.retriever import Retriever
from app.repositories.qa_repository import QARepository
from app.utils.md_parser import parse_md_to_chunks


def test_contextual_index_preserves_display_text():
    chunks = parse_md_to_chunks('test.md','### Q: Где подписаться?\nA: В разделе Персональное.')
    assert chunks[0].embedding_text == 'Где подписаться?\nВ разделе Персональное.'
    assert chunks[0].text == 'В разделе Персональное.'
    plain = parse_md_to_chunks('plain.md','Обычный текст.')
    assert plain[0].embedding_text == plain[0].text


def test_index_changes_with_encoder(monkeypatch):
    monkeypatch.setattr(settings,'domain_encoder_enabled',True)
    domain = fingerprint()
    monkeypatch.setattr(settings,'domain_encoder_enabled',False)
    assert fingerprint() != domain


def test_model_ranks_suggestions_and_deduplicates_answers(monkeypatch):
    rows = [
        dict(question='Как передать данные?', answer='Инструкция.', semantic_score=.45, trigram_score=.3),
        dict(question='До какого числа?',answer='Срок.', semantic_score=.98, trigram_score=.8),
        dict(question='Каков срок?',answer='Срок!', semantic_score=.92,trigram_score=.72),
    ]
    monkeypatch.setattr(QARepository,'find_hybrid_candidates',lambda **args:rows)
    class NLP:
        def embed(self, text):
            return [1.]
    assert Retriever(NLP()).suggest(None,'срок внесения данных') == ['До какого числа?', 'Как передать данные?']


def test_deadline_button_precedes_general_meter_help():
    from app.services.retriever import asks_meter_deadline
    assert asks_meter_deadline('Каков крайний срок сдачи показаний водомера?')
    assert asks_meter_deadline('До какого числа нужно передавать показания?')
    assert not asks_meter_deadline('Я пропустил срок сдачи показаний.')
    assert not asks_meter_deadline('Как подготовиться к передаче показаний?')
    assert not asks_meter_deadline('До какой даты нужно оплатить квитанцию?')
