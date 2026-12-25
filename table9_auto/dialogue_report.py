"""Измерение первого хода и доступности эталонного ответа через показанную кнопку."""
import csv
from pathlib import Path

from scoring import ACTIONS, cell, grade
from search_methods import NAMES


def analyze(rows, rules, follow_up):
    cases = []
    cache = {}
    for row in rows:
        if row["Метод"] != NAMES["cascade"]:
            continue
        rule = rules[row["Правило"]]
        expected = rule["action"]
        buttons = row["Подсказки"].split(" | ") if row["Подсказки"] else []
        payload = {"match_type": row["match_type"], "answer": row["Ответ"], "suggestions": buttons}
        first_ok = grade(rule, payload)[0]
        issued = ACTIONS[row["match_type"]] in ("answer", "clarification")
        accepted = int(bool(first_ok and issued))
        if (int(row["Зачёт реакции"]), int(row["Зачёт для Accuracy@1"])) != (first_ok, accepted):
            raise ValueError(f"Протокол и правила расходятся для {row['ID']}")
        hits = []
        if expected == "answer" and not accepted:
            for position, label in enumerate(buttons, 1):
                if label not in cache:
                    cache[label] = follow_up(label)
                if grade(rule, cache[label])[0]:
                    hits.append((position, label))
        useful_topics = expected == "clarification" and grade(
            rule, {"match_type": "clarification", "answer": "", "suggestions": buttons},
        )[0]
        cases.append({
            "ID": row["ID"], "Группа": row["Группа запросов"], "Запрос": row["Текст запроса"],
            "Ожидаемая реакция": row["Ожидаемая реакция"], "match_type": row["match_type"],
            "Зачёт для Accuracy@1": accepted, "Зачёт первой реакции с отказами": first_ok,
            "Была выдача": int(issued), "Подсказки": row["Подсказки"],
            "Эталонный ответ получен после выбора кнопки": int(bool(hits)),
            "Позиция первой подходящей кнопки": hits[0][0] if hits else "",
            "Проверенные подходящие кнопки": " | ".join(label for _, label in hits),
            "Кнопки охватывают два ожидаемых направления уточнения": int(useful_topics) if expected == "clarification" else "",
        })
    if not cases or len({r["ID"] for r in cases}) != len(cases):
        raise ValueError("Нужны уникальные строки полного каскада")
    return cases


def summarize(cases):
    total = len(cases)
    qa = [r for r in cases if r["Ожидаемая реакция"] == "Справочный ответ"]
    ambiguous = [r for r in cases if r["Ожидаемая реакция"] == "Уточнение"]
    outside = [r for r in cases if r["Ожидаемая реакция"] == "Отказ по тематике"]
    credited = sum(r["Зачёт для Accuracy@1"] for r in cases)
    first_qa = sum(r["Зачёт для Accuracy@1"] for r in qa)
    first_clar = sum(r["Зачёт для Accuracy@1"] for r in ambiguous)
    correct_refusals = sum(r["Зачёт первой реакции с отказами"] for r in outside)
    issued = sum(r["Была выдача"] for r in cases)
    next_qa = sum(r["Эталонный ответ получен после выбора кнопки"] for r in qa)
    summary = [
        ("Accuracy@1 по правилам таблицы 9", credited, total),
        ("Precision по правилам таблицы 9", credited, issued),
        ("Верный ответ сразу, среди запросов с эталонным ответом", first_qa, len(qa)),
        ("Обоснованное уточнение среди неполных запросов", first_clar, len(ambiguous)),
        ("Обоснованный отказ среди запросов вне тематики", correct_refusals, len(outside)),
        ("Корректная первая реакция с учётом ожидаемых отказов", credited + correct_refusals, total),
        ("Есть кнопка с эталонным ответом среди запросов, оставшихся без правильного ответа", next_qa, len(qa) - first_qa),
        ("Эталонный ответ сразу или после выбора подходящей кнопки", first_qa + next_qa, len(qa)),
    ]
    return [{"Показатель": name, "Числитель": num, "Знаменатель": denom,
             "Значение": num / denom if denom else None} for name, num, denom in summary]


def write_report(path, rows):
    with Path(path).open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(value) for key, value in row.items()})


def run_report(out, rules, retriever, session_factory):
    from app.services.chat import chat

    def follow_up(label):
        with session_factory() as db:
            return chat(db, retriever, label).model_dump()

    with (out / "protocol.csv").open(encoding="utf-8-sig", newline="") as stream:
        cases = analyze(csv.DictReader(stream, delimiter=";"), rules, follow_up)
    write_report(out / "dialogue_cases.csv", cases)
    write_report(out / "dialogue_summary.csv", summarize(cases))
