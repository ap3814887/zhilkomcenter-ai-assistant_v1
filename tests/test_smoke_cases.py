import json
from pathlib import Path

import pytest

from app.services.chat import chat
from test_chat import DummyRetriever

CASES = json.loads(Path('evaluation/smoke_cases.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['query'])
def test_acceptance_scenario_without_database(case):
    result = chat(None, DummyRetriever(), case['query'])
    assert result.match_type in case['match_types']
    for value in case.get('contains', []):
        assert value.lower() in result.answer.lower()
    for value in case.get('excludes', []):
        assert value.lower() not in result.answer.lower()
