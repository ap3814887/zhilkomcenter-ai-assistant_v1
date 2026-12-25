"""Изолированные режимы поиска и штатный сервис диалога выбранной версии."""
TRIGRAM_THRESHOLD = 0.20


NAMES = {
    'exact': 'Точное сопоставление',
    'trigram': 'Строковый поиск по карточкам',
    'semantic': 'Семантический поиск по карточкам',
    'fragments': 'Поиск по фрагментам документов',
    'cascade': 'Полный каскад',
    'hybrid': 'Гибридный поиск по карточкам',
}


def abstain():
    return {'match_type': 'no_answer', 'answer': 'Подходящий результат отсутствует.', 'sources': []}


def card(kind, answer, doc, question, score):
    return {'match_type': kind, 'answer': answer,
            'sources': [{'doc': doc, 'excerpt': question, 'score': float(score)}]}


def exact(query):
    from app.services.kb_memory import find_direct_answer
    hit = find_direct_answer(query)
    return card('exact', hit.answer, hit.doc, hit.question, hit.score) if hit else abstain()


def evaluate(mode, query, db, retriever):
    from sqlalchemy import text
    from app.core.config import settings
    from app.services.chat import chat
    from app.services.query_scope import needs_clarification
    if mode == 'cascade':
        return chat(db, retriever, query).model_dump()
    if mode == 'fragments':
        chunks = retriever.rag(db, query, top_k=settings.top_k)
        kept = [ch for ch in chunks if not needs_clarification(query, '', ch.text)][:2]
        if not kept:
            return abstain()
        return {'match_type': 'rag', 'answer': '\n\n'.join(ch.text for ch in kept),
                'passages': [ch.text for ch in kept],
                'sources': [{'doc': ch.doc, 'score': ch.score} for ch in kept]}
    if mode == 'trigram':
        row = db.execute(text("""
            SELECT question, answer, doc, similarity(question, :q) AS score
            FROM kb_qa WHERE similarity(question, :q) > :threshold
            ORDER BY score DESC, doc, id LIMIT 1
        """), {'q': query, 'threshold': TRIGRAM_THRESHOLD}).mappings().first()
    elif mode == 'semantic':
        row = retriever.fuzzy(db, query)
    else:
        raise ValueError(mode)
    return card('fuzzy', row['answer'], row['doc'], row['question'], row['score']) if row else abstain()
