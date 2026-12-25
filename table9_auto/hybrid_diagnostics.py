"""Проверка только hybrid_best. Ранжирование измеряется отдельно от решения о выдаче."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

from app.core.config import settings
from app.services.query_scope import needs_clarification
from app.services.retriever import adaptive_threshold

from scoring import cell, metrics, norm


def write_rows(path: Path, rows: list[dict]):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=';')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(value) for key, value in row.items()})


def passes(candidate, query, threshold):
    if candidate is None:
        return False
    # У эталонной v0.7.0 ветвь выдачи находится в chat(), у v0.7.1 она вынесена в accepts().
    if hasattr(candidate, 'accepts'):
        return candidate.accepts(query, threshold)
    return candidate.score >= threshold and not needs_clarification(query, candidate.question, candidate.answer)


def measure(cases, retriever, session_factory, cutoffs):
    details = []
    outcomes = {cutoff: [] for cutoff in cutoffs}
    answerable = correct_first = 0
    for case in cases:
        query = case['query']
        accepted = {norm(answer) for answer in case['accepted']}
        with session_factory() as db:
            candidate = retriever.hybrid_best(db, query)
        correct = bool(candidate and norm(candidate.answer) in accepted)
        answerable += bool(accepted)
        correct_first += correct
        for base in cutoffs:
            threshold = adaptive_threshold(query, base)
            issue = passes(candidate, query, threshold)
            outcomes[base].append(('answer' if issue else 'no_answer', int(issue and correct)))
        details.append({
            'ID': case['id'], 'Запрос': query, 'Ожидается карточка': int(bool(accepted)),
            'Первая карточка': candidate.question if candidate else '',
            'Текст карточки': candidate.answer if candidate else '',
            'Документ': candidate.doc if candidate else '',
            'Семантическая близость': candidate.semantic_score if candidate else None,
            'Триграммная близость': candidate.trigram_score if candidate else None,
            'Тематический бонус': candidate.category_bonus if candidate else None,
            'Итоговая оценка': candidate.score if candidate else None,
            'Порог выдачи': adaptive_threshold(query, settings.hybrid_answer_threshold),
            'Карточка прошла правила выдачи': int(outcomes[settings.hybrid_answer_threshold][-1][0] == 'answer'),
            'Эталонная карточка первая': int(correct) if accepted else None,
            'Вторая карточка с другим ответом': getattr(candidate, 'second_question', ''),
            'Оценка второй карточки': getattr(candidate, 'second_score', None),
        })
    summary = []
    for base, items in outcomes.items():
        result = metrics('hybrid', items)
        summary.append({'Базовый порог': base, **result, 'Запросов с эталонной карточкой': answerable,
                        'Эталонная карточка первая': correct_first,
                        'Доля верных первых карточек': correct_first/answerable if answerable else None})
    return details, summary


def choose_threshold(calibration):
    """Сохраняем точность исходного порога на калибровке, затем максимизируем число верных выдач."""
    base = float(settings.hybrid_answer_threshold)
    start = next(row for row in calibration if row['Базовый порог'] == base)
    floor = start['Precision'] or 0
    choices = [r for r in calibration if r['Precision'] is not None and r['Precision'] >= floor
               and r['Верных выданных'] > 0]
    if not choices:
        return base
    best = max(choices, key=lambda r: (r['Верных выданных'], r['Precision'], -abs(r['Базовый порог'] - base)))
    return best['Базовый порог']


def run_diagnostics(out, rows, rules, retriever, session_factory, calibration_path):
    cutoffs = sorted({0.65, 0.675, 0.70, float(settings.hybrid_answer_threshold)})
    shutil.copyfile(calibration_path, out/'calibration.json')
    calibration_bytes = (out/'calibration.json').read_bytes()
    development = json.loads(calibration_bytes)
    frozen = [{'id': r['ID'], 'query': r['Текст запроса'], 'accepted': rules[r['Правило']].get('accepted', [])}
              for r in rows]
    if {norm(r['query']) for r in development} & {norm(r['query']) for r in frozen}:
        raise ValueError('Повтор запроса между настройкой и контрольной выборкой.')
    print('Гибридный метод: настройка на отдельных 24 запросах…', flush=True)
    dev_details, dev_summary = measure(development, retriever, session_factory, cutoffs)
    chosen = choose_threshold(dev_summary)
    print('Гибридный метод: контроль на тех же 100 запросах таблицы 8…', flush=True)
    details, summary = measure(frozen, retriever, session_factory, cutoffs)
    write_rows(out/'hybrid_calibration.csv', dev_details)
    write_rows(out/'hybrid_protocol.csv', details)
    combined = []
    for name, results in [('Настройка', dev_summary), ('Контроль', summary)]:
        for result in results:
            combined.append({'Выборка': name, 'Выбран по настройке': int(result['Базовый порог'] == chosen),
                             **result})
    write_rows(out/'hybrid_thresholds.csv', combined)
    return {'selected_base': chosen, 'configured_base': settings.hybrid_answer_threshold,
            'tested_bases': cutoffs, 'calibration_size': len(development),
            'calibration_sha256': hashlib.sha256(calibration_bytes).hexdigest()}
