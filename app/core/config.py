from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app import __version__


def _project_root() -> Path:
    # Корень проекта определяем относительно app/core/config.py
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_title: str = "AI KB Assistant (V2)"
    app_version: str = __version__

    kb_dir: str = "knowledge_base"
    database_url: str = "postgresql+psycopg://kb_user:kb_pass@localhost:5432/kb_db"

    spacy_model: str = "ru_core_news_sm"
    domain_encoder_enabled: bool = True
    search_cache_size: int = Field(default=256, ge=0, le=4096)
    query_vector_cache_size: int = Field(default=256, ge=0, le=4096)
    chat_worker_threads: int = Field(default=12, ge=1, le=128)
    encoder_cpu_threads: int = Field(default=1, ge=1)
    encoder_parallel_calls: int = Field(default=2, ge=1)
    embedding_model: str = "cointegrated/rubert-tiny2"
    embedding_revision: str = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"

    # Разрешённые домены для браузера. По умолчанию только локальная разработка.
    cors_origins: List[str] = Field(default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"])

    top_k: int = 4

    # ---- Модификации 4 семестра: гибридное ранжирование и безопасность ----
    hybrid_semantic_weight: float = 0.65
    hybrid_trigram_weight: float = 0.25
    hybrid_category_weight: float = 0.10
    hybrid_answer_threshold: float = 0.70
    hybrid_maybe_threshold: float = 0.60

    # Адаптивный порог: для коротких и неполных запросов порог повышается,
    # чтобы система не выдавала случайный ответ.
    adaptive_threshold_enabled: bool = True
    short_query_tokens: int = 2
    short_query_threshold_bonus: float = 0.05

    # Фильтр предметной области и ограничения входного сообщения.
    domain_filter_enabled: bool = True
    domain_min_score: float = 0.01
    max_message_length: int = Field(default=500, ge=1, le=4000)
    max_request_bytes: int = Field(default=16384, ge=1024, le=65536)
    rate_limit_per_minute: int = Field(default=30, ge=1, le=10000)
    max_concurrent_requests: int = Field(default=4, ge=1, le=100)

    # Минимальный порог уверенности для RAG (0..1). Если ниже — не показываем «обрывки».
    rag_min_score: float = 0.80

    # Порог схожести для Q/A поиска (fuzzy match)
    min_sim: float = 0.55

    # Если семантическая схожесть вопроса с Q/A >= этого порога — отвечаем сразу.
    qa_answer_threshold: float = 0.70

    # Если семантическая схожесть вопроса с Q/A >= этого порога — отвечаем, но с оговоркой + показываем подсказки.
    qa_maybe_threshold: float = 0.60

    chunk_size: int = 900
    chunk_overlap: int = 140

    # ---- Настройки необязательного LLM-слоя для «оживления» ответов ----
    # Важно: LLM не ищет ответ сам, а только аккуратно перефразирует уже найденный ответ из БЗ.
    llm_enabled: bool = False
    llm_provider: str = "disabled"  # disabled | gigachat | yandexgpt
    llm_model: str = "GigaChat-2-Pro"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 500
    llm_timeout_seconds: float = 30.0
    llm_verify_ssl: bool = True

    # Путь к кастомному CA bundle для GigaChat. Нужен, если стандартного trust store в контейнере недостаточно.
    gigachat_ca_file: str = ""

    # Можно также использовать стандартную переменную SSL_CERT_FILE.
    ssl_cert_file: str = ""

    # GigaChat
    gigachat_auth_url: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    gigachat_api_url: str = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_client_id: str = ""
    gigachat_client_secret: str = ""

    # YandexGPT / Yandex Cloud AI Studio
    yandex_api_url: str = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
    yandex_api_key: str = ""
    yandex_folder_id: str = ""
    yandex_model_uri: str = "gpt://<folder_id>/yandexgpt-lite/latest"


    @model_validator(mode="after")
    def validate_limits(self):
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Нужно 0 <= CHUNK_OVERLAP < CHUNK_SIZE")
        weights = (self.hybrid_semantic_weight, self.hybrid_trigram_weight, self.hybrid_category_weight)
        if any(value < 0 for value in weights) or abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError("Веса гибридного поиска должны быть неотрицательными и давать сумму 1")
        if not 0 <= self.hybrid_maybe_threshold <= self.hybrid_answer_threshold <= 1:
            raise ValueError("Нужно 0 <= HYBRID_MAYBE_THRESHOLD <= HYBRID_ANSWER_THRESHOLD <= 1")
        if not 0 <= self.rag_min_score <= 1 or self.top_k < 1 or self.short_query_tokens < 1:
            raise ValueError("Некорректные параметры поиска")
        if not 0 <= self.short_query_threshold_bonus <= 1:
            raise ValueError("Некорректная прибавка к порогу")
        return self

    @property
    def kb_path(self) -> str:
        p = Path(self.kb_dir)
        if p.is_absolute():
            return str(p)
        return str(_project_root() / p)


settings = Settings()
