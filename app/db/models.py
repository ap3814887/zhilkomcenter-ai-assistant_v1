
from __future__ import annotations

from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import Text, Integer, String, UniqueConstraint
from pgvector.sqlalchemy import Vector


class Base(DeclarativeBase):
    pass


class KBQA(Base):
    __tablename__ = "kb_qa"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    doc: Mapped[str] = mapped_column(String(255), index=True)

    question: Mapped[str] = mapped_column(Text, nullable=False)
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
