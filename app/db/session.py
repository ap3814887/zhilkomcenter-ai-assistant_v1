from contextlib import nullcontext

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings

# Регистрация адаптера pgvector для psycopg.
# Нужна, чтобы psycopg корректно передавал/получал тип "vector" (pgvector),
# особенно когда мы передаём эмбеддинг как Python list[float] в параметрах запроса.
from pgvector.psycopg import register_vector


engine = create_engine(settings.database_url, pool_pre_ping=True)


@event.listens_for(engine, "connect")
def _on_connect(dbapi_connection, connection_record):
    # Подключаем поддержку типа vector для каждого нового соединения
    try:
        register_vector(dbapi_connection)
    except Exception:
        pass


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db():
    # Dependency для FastAPI
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Для HTTP-запроса соединение нужно только на время чтения из БД.
# Загрузчик и эксперименты могут передавать собственную транзакцию.
ReadSource = Session | sessionmaker[Session]


async def get_read_source() -> sessionmaker[Session]:
    return SessionLocal


def read_session(source: ReadSource):
    if isinstance(source, sessionmaker):
        return source()
    return nullcontext(source)
