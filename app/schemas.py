
from pydantic import BaseModel, Field
from typing import List, Literal, Optional


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Текст сообщения пользователя")


class SourceItem(BaseModel):
    doc: str = Field(..., description="Имя md-файла")
    score: float = Field(..., description="Оценка релевантности")
    excerpt: str = Field(..., description="Короткий фрагмент")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="Ответ ассистента")
    match_type: Literal["exact", "fuzzy", "rag", "none", "no_answer"] = Field(
        ...,
        description=(
            "exact=точный ответ из Q/A; fuzzy=похожий вопрос из Q/A; "
            "rag=ответ по фрагментам; none/no_answer=не нашли"
        ),
    )
    sources: List[SourceItem] = Field(default_factory=list, description="Источники")
    suggestions: Optional[List[str]] = Field(
        default=None,
        description="Подсказки похожих вопросов (если точного ответа нет)",
    )
