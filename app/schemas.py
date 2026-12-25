from pydantic import BaseModel, Field
from typing import List, Literal, Optional
from app.core.config import settings


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=settings.max_message_length, description="Текст сообщения пользователя")


class SourceItem(BaseModel):
    doc: str = Field(..., description="Имя md-файла или условный источник")
    score: float = Field(..., description="Оценка релевантности")
    excerpt: str = Field(..., description="Короткий фрагмент")
    title: Optional[str] = Field(default=None, description="Человекочитаемое название источника")
    url: Optional[str] = Field(default=None, description="Кликабельная ссылка на публичный раздел сайта")
    kind: Optional[str] = Field(default="site_section", description="Тип источника: site_section, site_search, internal")


class SuggestionItem(BaseModel):
    label: str = Field(..., description="Текст кнопки-подсказки")
    query: str = Field(..., description="Запрос, который будет отправлен при клике")
    url: Optional[str] = Field(default=None, description="Необязательная ссылка на раздел сайта")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="Ответ ассистента")
    match_type: Literal["exact", "alias", "fuzzy", "hybrid", "rag", "clarification", "security_refusal", "none", "no_answer"] = Field(
        ...,
        description=(
            "exact=точный ответ из Q/A; alias=явный алиас; fuzzy/hybrid=похожий вопрос из Q/A; "
            "rag=ответ по фрагментам; clarification=уточнение; security_refusal=безопасный отказ; none/no_answer=не нашли"
        ),
    )
    sources: List[SourceItem] = Field(default_factory=list, description="Кликабельные источники ответа")
    suggestions: Optional[List[SuggestionItem | str]] = Field(
        default=None,
        description="Кнопки-подсказки для уточнения запроса. Для совместимости допускаются строки.",
    )
