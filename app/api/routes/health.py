from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.db.session import get_read_source, read_session
from app.core.config import settings
from app.services.kb_version import index_is_current

router = APIRouter(tags=["health"])


@router.get("/health", summary="Готовность сервиса")
def health(request: Request, db: sessionmaker[Session] = Depends(get_read_source)):
    retriever = getattr(request.app.state, "retriever", None)
    database = False
    knowledge_base = False
    try:
        with read_session(db) as session:
            session.execute(text("SELECT 1"))
        database = True
        knowledge_base = index_is_current(db)
    except Exception:
        knowledge_base = False
    try:
        models = bool(retriever and retriever.models_ready())
    except Exception:
        models = False
    ready = database and knowledge_base and models
    return JSONResponse({"status": "ok" if ready else "degraded",
                         "checks": {"database": database, "knowledge_base": knowledge_base,
                                    "models": models}}, status_code=200 if ready else 503)


@router.get("/live", summary="Процесс запущен")
def live():
    return {"status": "ok"}

@router.get("/config", summary="Параметры интерфейса")
def public_config():
    return {"max_message_length": settings.max_message_length}
