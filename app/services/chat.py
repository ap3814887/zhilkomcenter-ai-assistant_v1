from __future__ import annotations

from typing import List
from sqlalchemy.orm import Session

from app.core.config import settings
from app.schemas import ChatResponse, SourceItem
from app.services.retriever import Retriever


def chat(db: Session, retriever: Retriever, message: str) -> ChatResponse:
    message = (message or "").strip()
    if not message:
        return ChatResponse(answer="Пустой запрос.", match_type="none", sources=[])

    # 1) Exact Q/A (строгое совпадение вопроса)
    exact = retriever.exact(db, message)
    if exact is not None:
        return ChatResponse(
            answer=exact["answer"],
            match_type="exact",
            sources=[SourceItem(doc=exact["doc"], score=1.0, excerpt=exact["question"])],
        )

    # 2) Семантическое совпадение по вопросам (kb_qa, эмбеддинги)
    best_qa = retriever.fuzzy_best(db, message)
    if best_qa is not None:
        score = float(best_qa.get("score", 0.0))

        # Если уверенность высокая (>= 80% по умолчанию) — отвечаем сразу.
        if score >= float(settings.qa_answer_threshold):
            return ChatResponse(
                answer=best_qa["answer"],
                match_type="fuzzy",
                sources=[
                    SourceItem(
                        doc=best_qa["doc"],
                        score=round(score, 4),
                        excerpt=best_qa["question"],
                    )
                ],
            )

        # Если уверенность «средняя», тоже отвечаем, но добавляем подсказки.
        # Подсказки показываем только когда НЕ уверены.
        if score >= float(settings.qa_maybe_threshold):
            suggestions = retriever.suggest(db, message, limit=5)
            return ChatResponse(
                answer=(
                    "Похоже, вы имели в виду следующий вопрос из базы знаний. "
                    "Если это не то — уточните формулировку.\n\n"
                    f"{best_qa['answer']}"
                ),
                match_type="fuzzy",
                sources=[
                    SourceItem(
                        doc=best_qa["doc"],
                        score=round(score, 4),
                        excerpt=best_qa["question"],
                    )
                ],
                suggestions=suggestions,
            )

    # 3) RAG по чанкам (kb_chunks)
    chunks = retriever.rag(db, message, top_k=settings.top_k)

    if not chunks:
        suggestions = retriever.suggest(db, message, limit=5)
        return ChatResponse(
            answer=(
                "Точного ответа в справке не найдено. "
                "Попробуйте переформулировать вопрос или уточнить детали."
            ),
            match_type="no_answer",
            sources=[],
            suggestions=suggestions,
        )

    answer_blocks = []
    sources: List[SourceItem] = []
    for ch in chunks[:2]:
        txt = ch.text.strip()
        if len(txt) > 800:
            txt = txt[:800].rstrip() + "…"
        answer_blocks.append(f"— ({ch.doc})\n{txt}")
        sources.append(
            SourceItem(
                doc=ch.doc,
                score=round(ch.score, 4),
                excerpt=(ch.text[:400].rstrip() + "…") if len(ch.text) > 400 else ch.text,
            )
        )

    return ChatResponse(
        answer="Нашёл релевантные фрагменты на сайте:\n\n" + "\n\n".join(answer_blocks),
        match_type="rag",
        sources=sources,
    )
