from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.services.retriever import Retriever
from app.core.config import settings

router = APIRouter(tags=["nlp"])


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=settings.max_message_length, description="Текст для анализа")


@router.post(
    "/nlp/analyze",
    summary="NLP-анализ текста (токены/леммы/POS)",
    description="Удобно для проверки, что spaCy-предобработка работает.",
)
def analyze(payload: AnalyzeRequest, request: Request):
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="Текст не должен быть пустым")
    retriever: Retriever | None = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="NLP не инициализирован")

    # Используем публичный метод retriever, а не прямой доступ к приватному полю.
    info = retriever.analyze_text(payload.text)
    return {
        "tokens": info.tokens,
        "lemmas": info.lemmas,
        "pos": info.pos,
    }
