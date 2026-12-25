
import logging

from anyio import to_thread

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.exc import SQLAlchemyError

from sqlalchemy.orm import Session, sessionmaker

from app.db.session import get_read_source
from app.schemas import ChatRequest, ChatResponse
from app.services.chat import chat
from app.services.llm import LLMClient
from app.services.retriever import Retriever
from app.services.kb_version import fingerprint, index_is_current
from app.services.kb_memory import document_snapshot

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Отправить сообщение ассистенту",
    description=(
        "Алгоритм:\n"
        "1) Проверка безопасности и предметной области\n"
        "2) NLP-предобработка и точное сопоставление\n"
        "3) Гибридное ранжирование Q/A\n"
        "4) RAG-поиск по чанкам, если уверенного Q/A ответа нет\n\n"
        "Ответ может содержать кликабельные sources и кнопки suggestions."
    ),
)
async def chat_endpoint(payload: ChatRequest, request: Request, db: sessionmaker[Session] = Depends(get_read_source)) -> ChatResponse:
    if not payload.message.strip():
        raise HTTPException(status_code=422, detail="Сообщение не должно быть пустым")

    retriever: Retriever | None = getattr(request.app.state, "retriever", None)
    llm: LLMClient | None = getattr(request.app.state, "llm", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="Ретривер не инициализирован")

    try:
        documents, version = await request.app.state.index_checks.run(db, _verified_documents)
        cache = getattr(request.app.state, "search_cache", None)
        def respond():
            with document_snapshot(documents):
                return chat(db, retriever.for_request(), payload.message, llm=llm,
                            search_cache=cache, index_version=version)
        return await to_thread.run_sync(respond, limiter=getattr(request.app.state, "chat_limiter", None))
    except (SQLAlchemyError, OSError, ValueError) as exc:
        logger.warning("Chat backend unavailable: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="База знаний временно недоступна.") from None

def _verified_documents(db):
    with document_snapshot() as documents:
        if not index_is_current(db):
            raise HTTPException(status_code=503, detail="База знаний обновляется. Повторите позже.")
        return documents, fingerprint()
