
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas import ChatRequest, ChatResponse
from app.services.chat import chat
from app.services.retriever import Retriever

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Отправить сообщение ассистенту",
    description=(
        "Алгоритм:\n"
        "1) NLP-предобработка (spaCy)\n"
        "2) Поиск точного ответа (pg_trgm similarity по леммам)\n"
        "3) Если не нашли — RAG поиск по чанкам (pgvector)\n\n"
        "Если найден точный вопрос — ответ возвращается строго как в базе знаний."
    ),
)
def chat_endpoint(payload: ChatRequest, request: Request, db: Session = Depends(get_db)) -> ChatResponse:
    if not payload.message.strip():
        raise HTTPException(status_code=422, detail="Сообщение не должно быть пустым")

    retriever: Retriever | None = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="Ретривер не инициализирован")

    return chat(db, retriever, payload.message)
