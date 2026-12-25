#!/bin/sh
set -e

echo "[start] waiting for database..."
python - <<'PY'
import time
from sqlalchemy import create_engine, text
from app.core.config import settings

engine = create_engine(settings.database_url)
last = None
for _ in range(60):
    try:
        with engine.connect() as conn:
            conn.execute(text('SELECT 1'))
        print('[start] database is ready')
        break
    except Exception as exc:
        last = exc
        time.sleep(1)
else:
    raise SystemExit('Database is not ready after 60 attempts')
engine.dispose()
PY

echo "[start] applying migrations..."
python -m alembic upgrade head

echo "[start] checking knowledge base index..."
python -m app.cli ingest

echo "[start] starting API..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --no-proxy-headers --no-access-log
