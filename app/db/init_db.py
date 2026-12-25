from sqlalchemy import text

from app.db.session import engine


def init_database() -> None:
    # На старте приложения включаем только расширения Postgres.
    # Сами таблицы теперь создаются ТОЛЬКО через Alembic,
    # чтобы не было конфликта между create_all() и миграциями.
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm;"))
        conn.commit()
