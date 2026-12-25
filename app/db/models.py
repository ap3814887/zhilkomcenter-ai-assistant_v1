from __future__ import annotations

from pgvector.sqlalchemy import Vector
from sqlalchemy import Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class KBQA(Base):
    __tablename__ = "kb_qa"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    doc: Mapped[str] = mapped_column(String(255), index=True)

    # Отдельный индекс на question ускорит LIKE/similarity сценарии вместе с pg_trgm.
    question: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    answer: Mapped[str] = mapped_column(Text, nullable=False)

    question_lemmas: Mapped[str] = mapped_column(Text, nullable=False, index=True)

    # rubert-tiny2 -> 312
    embedding: Mapped[list[float]] = mapped_column(Vector(312), nullable=False)

    __table_args__ = (UniqueConstraint("doc", "question", name="uq_doc_question"),)


class KBChunk(Base):
    __tablename__ = "kb_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    doc: Mapped[str] = mapped_column(String(255), index=True)
    chunk_id: Mapped[int] = mapped_column(Integer, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)

    embedding: Mapped[list[float]] = mapped_column(Vector(312), nullable=False)

class KBIndexState(Base):
    __tablename__ = "kb_index_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
