"""Собирает размеченные примеры из карточек, словаря формулировок и авторской разметки."""
import csv
import json
from collections import Counter
from pathlib import Path

from app.services.kb_memory import normalize_question as norm, load_direct_qa
from app.services.quick_answers import ALIASES

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / 'table9_auto'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=';'))


def build():
    cards = {card.question: card for card in load_direct_qa()}
    authored = read_csv(HERE / 'wordings.csv')
    if len(authored) != len(cards) or {row['question'] for row in authored} != set(cards):
        raise ValueError('Нужна одна строка wordings.csv для каждой действующей карточки.')
    reserved = {norm(row['Текст запроса']) for row in read_csv(BENCH / '100_requests.csv')}
    reserved.update(norm(row['query']) for row in json.loads((BENCH / 'calibration.json').read_text('utf8')))
    holdout = {norm(row['holdout']) for row in authored}
    if len(holdout) != len(cards) or reserved & holdout:
        raise ValueError('Проверочные формулировки повторяются или пересекаются с контролем.')
    canonical_forms = {norm(q) for q in cards}
    by_form = {}
    for row in authored:
        q, neg = row['question'], row['confuser']
        if neg not in cards or norm(cards[q].answer) == norm(cards[neg].answer):
            raise ValueError(f'Проверьте контрпример для {q}')
        forms = [('holdout', 'authored', row['holdout'])]
        forms.extend(('train', 'authored', value) for name, value in row.items()
                     if name.startswith('train_') and value and value.strip())
        forms.extend(('train','alias',key) for key,target in ALIASES.items() if target == q)
        for split, source, query in forms:
            key = norm(query)
            if not key:
                raise ValueError('Пустая формулировка')
            if split == 'train' and (key in reserved or key in holdout or key in canonical_forms):
                continue
            if key in by_form:
                if by_form[key]['positive_question'] != q:
                    raise ValueError(f'Два эталона: {query}')
                continue
            by_form[key] = dict(split=split,source=source,query=query,positive_question=q,
                                positive_passage=cards[q].answer,negative_question=neg,
                                negative_passage=cards[neg].answer,doc=cards[q].doc)
    rows = list(by_form.values())
    if {r['positive_question'] for r in rows if r['split']=='train'} != set(cards):
        raise ValueError('Есть вопросы без обучающих примеров.')
    with (HERE/'dataset.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(len(cards),'карточек;',Counter(r['split'] for r in rows))


if __name__ == '__main__':
    build()
