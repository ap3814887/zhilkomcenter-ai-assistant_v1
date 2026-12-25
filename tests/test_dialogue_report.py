from pathlib import Path


def test_first_answers_refusals_and_replayed_buttons_are_distinct(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "table9_auto"))
    from dialogue_report import analyze, summarize
    rules = {"a": {"action": "answer", "accepted": ["Искомый текст."]},
             "c": {"action": "clarification", "options": ["срок", "способ"]},
             "r": {"action": "refusal", "marker": "вне тематики"}}
    def row(n, rule, kind, text, buttons, ok, credit):
        expect = {"a": "Справочный ответ", "c": "Уточнение", "r": "Отказ по тематике"}
        return {"Метод": "Полный каскад", "ID": str(n), "Группа запросов": "тест", "Текст запроса": str(n),
                "Правило": rule, "Ожидаемая реакция": expect[rule], "match_type": kind, "Ответ": text,
                "Подсказки": buttons, "Зачёт реакции": str(ok), "Зачёт для Accuracy@1": str(credit)}
    rows = [row(1, "a", "exact", "Искомый текст.", "Срок?", 1, 1),
            row(2, "a", "no_answer", "Уточните", "Другое? | Срок?", 0, 0),
            row(3, "a", "clarification", "Уточните", "Срок? | Дата?", 0, 0),
            row(4, "c", "clarification", "Уточните", "Срок? | Способ?", 1, 1),
            row(5, "c", "no_answer", "Уточните", "Срок? | Способ?", 0, 0),
            row(6, "r", "security_refusal", "Вне тематики", "", 1, 0)]
    calls = []
    def follow(label):
        calls.append(label)
        return {"match_type": "exact", "answer": "Другое." if label == "Другое?" else "Искомый текст."}
    result = analyze(rows, rules, follow)
    assert calls == ["Другое?", "Срок?", "Дата?"]
    assert result[1]["Позиция первой подходящей кнопки"] == 2
    assert result[2]["Эталонный ответ получен после выбора кнопки"] == 1
    assert result[4]["Зачёт для Accuracy@1"] == 0
    assert result[4]["Кнопки охватывают два ожидаемых направления уточнения"] == 1
    numbers = [(r["Числитель"], r["Знаменатель"]) for r in summarize(result)]
    assert numbers == [(2, 6), (2, 3), (1, 3), (1, 2), (1, 1), (3, 6), (2, 2), (3, 3)]
