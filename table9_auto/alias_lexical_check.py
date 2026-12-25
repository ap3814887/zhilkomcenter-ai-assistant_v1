"""Сравнение ранга по формулировке карточки и по карточке со словарём. Без порога."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

from scoring import norm

HERE = Path(__file__).resolve().parent


def measure(rows, rules, calibration):
    from app.services.kb_memory import load_direct_qa
    from app.services.quick_answers import alias_trigram_scores, word_trigrams

    cases = [(r['ID'], r['Текст запроса'], r['Группа запросов'], rules[r['Правило']].get('accepted', []))
             for r in rows]
    cases.extend((r['id'], r['query'], 'Настроечные запросы с эталонным ответом', r['accepted']) for r in calibration)
    cards = load_direct_qa()
    words = {card.question: word_trigrams(card.question) for card in cards}
    details = []
    groups = defaultdict(list)
    for case_id, query, group, answers in cases:
        if not answers:
            continue
        query_grams = word_trigrams(query)
        scores = {q: len(query_grams & grams) / len(query_grams | grams) for q, grams in words.items()}
        alias_scores = alias_trigram_scores(query, words)
        base = max(cards, key=lambda c: scores[c.question])
        revised = max(cards, key=lambda c: max(scores[c.question], alias_scores.get(c.question, 0.0)))
        accepted = {norm(answer) for answer in answers}
        old_ok, new_ok = int(norm(base.answer) in accepted), int(norm(revised.answer) in accepted)
        groups[group].append((old_ok, new_ok))
        details.append({'ID': case_id, 'Запрос': query, 'Группа': group, 'Первая карточка без алиасов': base.question,
                        'Первая карточка с алиасами': revised.question, 'Зачёт без алиасов': old_ok,
                        'Зачёт с алиасами': new_ok})
    totals = []
    for name, flags in groups.items():
        totals.append({'Группа': name, 'Число запросов с эталонным ответом': len(flags),
                       'Верная первая карточка без алиасов': sum(old for old, _ in flags),
                       'Верная первая карточка с алиасами': sum(new for _, new in flags),
                       'Исправлено': flags.count((0, 1)), 'Ухудшилось': flags.count((1, 0))})
    return totals, details


def run(folder, out):
    from auto import load_dataset
    from dialogue_report import write_report

    rows, rules = load_dataset(folder)
    calibration = json.loads((folder/'calibration.json').read_text(encoding='utf-8'))
    totals, details = measure(rows, rules, calibration)
    write_report(out/'alias_lexical_summary.csv', totals)
    write_report(out/'alias_lexical_cases.csv', details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Каталог для нового отчёта')
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    args.output.mkdir(parents=True, exist_ok=True)
    run(HERE, args.output)
