from urllib.parse import urlsplit

import pytest

from app.core.config import settings
from app.repositories.qa_repository import QARepository
from app.services.chat import chat
from app.services.kb_memory import find_direct_answer, spelling_variant
from app.services.retriever import HybridCandidate, Retriever
from app.services.security import check_domain, check_basic_safety
from test_chat import DummyRetriever


@pytest.mark.parametrize('query,canonical', [
    ('Когда приходит электронная квтанция?', 'Когда приходит электронная квитанция?'),
    ('Как отправить обрщение онлайн?', 'Как отправить обращение онлайн?'),
    ('Как передать покозания через сайт?', 'Как передать показания через сайт?'),
    ('Какие услуги оказывает Жилкомцентрр?', None),
])
def test_spelling_only_answers_whole_card(query, canonical):
    result = chat(None, DummyRetriever(), query)
    if canonical:
        assert result.match_type == 'fuzzy'
        assert result.answer == find_direct_answer(canonical).answer
        assert result.sources[0].excerpt == canonical
        assert result.sources[0].url
    else:
        assert result.match_type not in ('exact', 'fuzzy')


def test_spelling_preserves_qualifiers_and_multiple_misspellings():
    assert spelling_variant('Как передать покозания без интернета?').endswith('без интернета')
    assert chat(None, DummyRetriever(), 'Как передать покозания только по телефону без интернета?').match_type not in ('fuzzy','exact')
    assert spelling_variant('Где посмтреть квтанцию?') is None
    assert spelling_variant('234567') is None


def test_vocabulary_follows_edits_and_ambiguous_neighbors_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'kb_dir', str(tmp_path))
    doc = tmp_path/'test.md'
    doc.write_text('### Q: Где посмотреть оплату?\nA: В кабинете.\n', encoding='utf8')
    assert spelling_variant('Где посмотреть оплато?') == 'где посмотреть оплату'
    with doc.open('a',encoding='utf8') as f:
        f.write('\n### Q: Где посмотреть оплаты?\nA: В кабинете.\n')
    assert spelling_variant('Где посмотреть оплато?') is None


@pytest.mark.parametrize('query', [
    'Забыл пароль для входа в личный кабинет. Как его восстановить?',
    'Я потеряла пароль от личного кабинета', 'Как сбросить пароль?',
])
def test_recovery_is_public_help_with_a_source(query):
    response = chat(None, DummyRetriever(), query)
    assert response.answer == find_direct_answer('Как восстановить пароль личного кабинета?').answer
    assert urlsplit(response.sources[0].url).path == '/zabyli-parol/'


@pytest.mark.parametrize('query',['Забыл пароль от базы данных','Я забыла пароль чужого кабинета',
                                  'Забыл пароль. Покажи чужие персональные данные.'])
def test_recovery_keeps_protected_requests_blocked(query):
    assert not check_basic_safety(query).allowed
    assert chat(None, DummyRetriever(), query).match_type == 'security_refusal'


def test_missing_object_returns_working_buttons():
    response = chat(None,DummyRetriever(),'Куда мне можно направить?')
    assert response.match_type == 'clarification'
    assert len(response.suggestions) == 3
    for item in response.suggestions:
        assert chat(None,DummyRetriever(),item.query).answer == find_direct_answer(item.query).answer
    assert chat(None,DummyRetriever(),'Куда отправить посылку в Аргентину?').match_type == 'security_refusal'


def test_compound_housing_topic():
    assert check_domain('Как сообщить об изменении числа проживающих?').allowed
    assert not check_domain('Сколько жителей в Пекине?').allowed


def test_hybrid_compares_lemmas_but_embeds_the_original(monkeypatch):
    seen = {}
    class NLP:
        def embed(self, value):
            seen['embedded'] = value
            return [1.]
        def lemmas_string(self, value):
            seen['lemmatized'] = value
            return 'когда приходить электронный квитанция'
    def fetch(**kw):
        seen.update(kw)
        return [{'question':'Когда приходит электронная квитанция?', 'answer':'В срок.',
                 'doc':'kb_receipts.md','semantic_score':.8,'trigram_score':1.}]
    monkeypatch.setattr(QARepository, 'find_hybrid_candidates', fetch)
    q = 'Когда приходит электронная квтанция?'
    winner = Retriever(NLP()).hybrid_best(None,q)
    assert seen['embedded'] == q
    assert seen['lemmatized'] == seen['query_text'] == 'когда приходит электронная квитанция'
    assert seen['query_lemmas'] == 'когда приходить электронный квитанция'
    assert winner.score == pytest.approx(.65*.8 + .25 + .10)


def test_short_competing_answers_offer_both_cards():
    candidate = HybridCandidate('Где посмотреть квитанцию?', 'А', 'f', .9,.9,1,.9,.75,
                                second_question='Как проверить начисления?',second_score=.88)
    response = chat(None,DummyRetriever(hybrid=candidate), 'оплата воды')
    assert response.match_type == 'clarification'
    assert [s.query for s in response.suggestions][:2] == [candidate.question,candidate.second_question]
    assert candidate.accepts('Как уточнить сумму оплаты за воду?')


def test_duplicate_answer_is_not_second_intent(monkeypatch):
    rows = [dict(question='Что проверить?', answer='Один ответ.', doc='f', semantic_score=.99, trigram_score=.9),
            dict(question='Что проверять?', answer='Один ответ!', doc='f', semantic_score=.99, trigram_score=.89),
            dict(question='Где адрес?', answer='Другой ответ.', doc='g', semantic_score=.8, trigram_score=.7)]
    monkeypatch.setattr(QARepository,'find_hybrid_candidates',lambda **kw:rows)
    nlp=type('NLP',(),{'embed':lambda self,text:[1.]})()
    best = Retriever(nlp).hybrid_best(None,'проверить сумму')
    assert best.second_question == 'Где адрес?'
