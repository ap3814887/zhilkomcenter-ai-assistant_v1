
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.services.retriever import Retriever

router = APIRouter(tags=["nlp"])


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Текст для анализа")


@router.post(
    "/nlp/analyze",
    summary="NLP-анализ текста (токены/леммы/POS)",
    description="Удобно для проверки, что spaCy-предобработка работает.",
)
def analyze(payload: AnalyzeRequest, request: Request):
    retriever: Retriever | None = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="NLP не инициализирован")

    # NLPService спрятан внутри Retriever
    nlp = retriever._nlp  

    info = nlp.analyze(payload.text)
    return {
        "tokens": info.tokens,
        "lemmas": info.lemmas,
        "pos": info.pos,
    }
