
from sqlalchemy import text

from app.db.models import Base
from app.db.session import engine


def init_database() -> None:
    # Включаем расширения Postgres
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm;"))
        conn.commit()

    # Создаём таблицы
    Base.metadata.create_all(bind=engine)
