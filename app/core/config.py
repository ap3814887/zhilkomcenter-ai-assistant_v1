
from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    # Корень проекта определяем относительно app/core/config.py
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_title: str = "AI KB Assistant (V2)"
    app_version: str = "0.2.0"

    kb_dir: str = "knowledge_base"
    database_url: str = "postgresql+psycopg://kb_user:kb_pass@localhost:5432/kb_db"

    spacy_model: str = "ru_core_news_sm"
    embedding_model: str = "cointegrated/rubert-tiny2"

    top_k: int = 4

    # Минимальный порог уверенности для RAG (0..1). Если ниже — не показываем «обрывки».
    rag_min_score: float = 0.80

    # Порог схожести для Q/A поиска (fuzzy match)
    min_sim: float = 0.55

    # Если семантическая схожесть вопроса с Q/A >= этого порога — отвечаем сразу (как современный чат-бот)
    qa_answer_threshold: float = 0.70

    # Если семантическая схожесть вопроса с Q/A >= этого порога — отвечаем, но с оговоркой + показываем подсказки
    qa_maybe_threshold: float = 0.60

    chunk_size: int = 900
    chunk_overlap: int = 140

    @property
    def kb_path(self) -> str:
        p = Path(self.kb_dir)
        if p.is_absolute():
            return str(p)
        return str(_project_root() / p)


settings = Settings()
