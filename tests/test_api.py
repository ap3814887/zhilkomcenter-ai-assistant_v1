import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.session import get_read_source
from app.main import create_app
from app.api.routes import chat as chat_routes, health as health_routes
from test_chat import DummyRetriever


class DB:
    def execute(self, *args, **kwargs):
        pass

    def rollback(self):
        pass


@pytest.fixture
def client(monkeypatch):
    app = create_app()
    app.state.retriever = DummyRetriever()
    app.state.retriever.for_request = lambda: app.state.retriever
    app.state.retriever.models_ready = lambda: True
    app.state.retriever.analyze_text = lambda text: type("Info", (), {"tokens": [text], "lemmas": [text], "pos": ["X"]})()
    app.dependency_overrides[get_read_source] = lambda: DB()
    monkeypatch.setattr(chat_routes, "index_is_current", lambda db: True)
    monkeypatch.setattr(health_routes, "index_is_current", lambda db: True)
    # Startup with real models belongs to integration checks.
    return TestClient(app)


def test_api_chat_response(client):
    result = client.post("/api/v1/chat", json={"message": "Как передать показания?"})
    assert result.status_code == 200
    assert result.json()["match_type"] == "exact"
    assert result.json()["sources"][0]["url"].startswith("https://zkc-nk.ru/")


@pytest.mark.parametrize("path,key", [("/api/v1/chat", "message"), ("/api/v1/nlp/analyze", "text")])
@pytest.mark.parametrize("value", ["", "   ", "а" * 501])
def test_text_validation(client, path, key, value):
    assert client.post(path, json={key: value}).status_code == 422


def test_nlp_valid_request(client):
    assert client.post("/api/v1/nlp/analyze", json={"text": "вода"}).status_code == 200


def test_body_size_limit(client):
    assert client.post("/api/v1/chat", content=b"x" * 17000).status_code == 413


def test_malformed_json(client):
    assert client.post("/api/v1/chat", content="{", headers={"Content-Type": "application/json"}).status_code == 422


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
    for _ in range(2):
        assert client.post("/api/v1/chat", json={"message": "телефон"}).status_code == 200
    result = client.post("/api/v1/chat", json={"message": "телефон"})
    assert result.status_code == 429
    assert "Retry-After" in result.headers


def test_health_and_live(client):
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/live").status_code == 200


def test_stale_index_is_not_served(client, monkeypatch):
    monkeypatch.setattr(chat_routes, "index_is_current", lambda db: False)
    monkeypatch.setattr(health_routes, "index_is_current", lambda db: False)
    assert client.post("/api/v1/chat", json={"message": "телефон"}).status_code == 503
    assert client.get("/api/v1/health").status_code == 503


def test_ui_and_static_assets_available(client):
    assert client.get("/assistant").status_code == 200
    assert client.get("/static/assistant.js").status_code == 200


@pytest.mark.parametrize("message,expected,has_source", [
    ("Когда приходит электронная квтанция?", "fuzzy", True),
    ("Забыл пароль для входа в личный кабинет. Как его восстановить?", "alias", True),
    ("Куда отправить?", "clarification", False),
    ("Забыл пароль от базы данных", "security_refusal", False),
])
def test_search_update_through_chat_endpoint(client, message, expected, has_source):
    result = client.post("/api/v1/chat", json={"message": message})
    assert result.status_code == 200
    payload = result.json()
    assert payload["match_type"] == expected
    assert bool(payload["sources"]) is has_source
    if has_source:
        assert payload["sources"][0]["url"]
    if expected == "clarification":
        assert len(payload["suggestions"]) == 3
        for item in payload["suggestions"]:
            followup = client.post("/api/v1/chat", json={"message": item["query"]})
            assert followup.status_code == 200
            assert followup.json()["match_type"] == "exact"


@pytest.mark.parametrize("query", ["Сколько времени?", "Показания", "Документы на квартиру"])
def test_topic_questions_work_as_next_api_message(client, query):
    first = client.post("/api/v1/chat", json={"message": query})
    assert first.status_code == 200
    reply = first.json()
    assert reply["match_type"] == "clarification"
    assert len(reply["suggestions"]) >= 2
    for button in reply["suggestions"]:
        follow = client.post("/api/v1/chat", json={"message": button["query"]})
        assert follow.status_code == 200
        assert follow.json()["match_type"] == "exact"
        assert follow.json()["sources"][0]["url"]


@pytest.mark.parametrize("query", [
    "Где сделать поверку водомера?",
    "Подскажите, где на сайте вводить цифры водомера, пожалуйста?",
    "Где получить консультацию о сумме в квитанции?",
])
def test_alias_files_are_used_by_chat_endpoint(client, query):
    from app.services.quick_answers import find_quick_answer
    response = client.post("/api/v1/chat", json={"message": query})
    assert response.status_code == 200
    payload = response.json()
    expected = find_quick_answer(query)
    assert payload["match_type"] == "alias"
    assert payload["answer"] == expected.answer
    assert payload["sources"][0]["doc"] == expected.doc


def test_search_cache_on_chat_route_tracks_index_and_readiness(client, monkeypatch):
    from app.services import chat as service
    from app.services.search_cache import SearchCache
    from app.schemas import ChatResponse

    client.app.state.search_cache = SearchCache(2)
    calls = []
    def slow_search(db, retriever, message, corrected, llm):
        calls.append(message)
        return ChatResponse(answer=f"Материал {len(calls)}", match_type="hybrid")
    monkeypatch.setattr(service, "_search", slow_search)
    version = ["v1"]
    monkeypatch.setattr(chat_routes, "fingerprint", lambda: version[0])
    def ask():
        return client.post("/api/v1/chat", json={"message": "Какие сведения нужны для перерасчета за отопление зимой?"})
    first = ask().json()
    assert first["answer"] == "Материал 1"
    assert ask().json() == first
    version[0] = "v2"
    assert ask().json()["answer"] == "Материал 2"
    monkeypatch.setattr(chat_routes, "index_is_current", lambda db: False)
    assert ask().status_code == 503
    assert len(calls) == 2
