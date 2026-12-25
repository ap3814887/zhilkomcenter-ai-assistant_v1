"""Условия парного сравнения и выбор порога гибридного поиска."""
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import settings


@pytest.fixture
def bench(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "table9_auto"
    monkeypatch.syspath_prepend(str(root))
    import auto
    import hybrid_diagnostics
    return root, auto, hybrid_diagnostics


def test_calibration_is_separate_and_covers_reference_cards(bench):
    from app.services.kb_memory import load_direct_qa

    root, auto, _ = bench
    controls, rules = auto.load_dataset(root)
    calibration = json.loads((root / "calibration.json").read_text(encoding="utf-8"))
    control_queries = {auto.norm(row["Текст запроса"]) for row in controls}
    calibration_queries = {auto.norm(row["query"]) for row in calibration}
    known = {auto.norm(card.answer) for card in load_direct_qa()}
    assert len(control_queries) == 100
    assert sum(bool(rules[row["Правило"]].get("accepted")) for row in controls) == 70
    assert len(calibration_queries) == len(calibration) == 24
    assert control_queries.isdisjoint(calibration_queries)
    assert sum(bool(row["accepted"]) for row in calibration) == 16
    for row in calibration:
        assert all(auto.norm(answer) in known for answer in row["accepted"])


def test_choose_threshold_preserves_precision_of_default(bench, monkeypatch):
    _, _, diagnostic = bench
    monkeypatch.setattr(settings, "hybrid_answer_threshold", 0.70)
    def row(threshold, precision, correct):
        return {"Базовый порог": threshold, "Precision": precision, "Верных выданных": correct}
    assert diagnostic.choose_threshold([row(.70, .8, 8), row(.65, .6, 9), row(.675, .82, 9)]) == .675
    assert diagnostic.choose_threshold([row(.65, None, 0), row(.70, None, 0)]) == .70


def test_candidate_rank_and_accepted_answers_are_counted_separately(bench, monkeypatch):
    _, _, diagnostic = bench
    monkeypatch.setattr(settings, "hybrid_answer_threshold", .70)
    monkeypatch.setattr(settings, "adaptive_threshold_enabled", False)
    hit = SimpleNamespace(question="Вопрос", answer="Ответ", doc="test.md", score=.68,
                          semantic_score=.7, trigram_score=.5, category_bonus=1.)
    samples = [
        {"id": "a", "query": "полный вопрос", "accepted": ["Ответ"]},
        {"id": "b", "query": "пусто", "accepted": []},
    ]
    retriever = SimpleNamespace(hybrid_best=lambda db, q: hit if q == "полный вопрос" else None)
    details, summary = diagnostic.measure(samples, retriever, nullcontext, [.65, .70])
    assert len(details) == 2
    assert [row["Эталонная карточка первая"] for row in details] == [1, None]
    assert [row["Карточка прошла правила выдачи"] for row in details] == [0, 0]
    assert [row["Accuracy@1"] for row in summary] == [.5, 0.]
    assert [row["Precision"] for row in summary] == [1., None]
    assert all(row["Доля верных первых карточек"] == 1. for row in summary)
