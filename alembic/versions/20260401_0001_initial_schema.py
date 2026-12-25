"""initial schema with extensions and indexes

Revision ID: 20260401_0001
Revises: None
Create Date: 2026-04-01 12:00:00
"""

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector


revision = "20260401_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.create_table(
        "kb_qa",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("doc", sa.String(length=255), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("question_lemmas", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(dim=312), nullable=False),
        sa.UniqueConstraint("doc", "question", name="uq_doc_question"),
    )
    op.create_index("ix_kb_qa_doc", "kb_qa", ["doc"], unique=False)
    op.create_index("ix_kb_qa_question", "kb_qa", ["question"], unique=False)
    op.create_index("ix_kb_qa_question_lemmas", "kb_qa", ["question_lemmas"], unique=False)

    op.create_table(
        "kb_chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("doc", sa.String(length=255), nullable=False),
        sa.Column("chunk_id", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(dim=312), nullable=False),
    )
    op.create_index("ix_kb_chunks_doc", "kb_chunks", ["doc"], unique=False)
    op.create_index("ix_kb_chunks_chunk_id", "kb_chunks", ["chunk_id"], unique=False)

    # Индексы ниже критичны для скорости поиска на росте базы знаний.
    op.execute("CREATE INDEX IF NOT EXISTS ix_kb_qa_embedding_ivfflat ON kb_qa USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_kb_chunks_embedding_ivfflat ON kb_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_kb_qa_question_trgm ON kb_qa USING gin (question gin_trgm_ops)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_kb_qa_question_trgm")
    op.execute("DROP INDEX IF EXISTS ix_kb_chunks_embedding_ivfflat")
    op.execute("DROP INDEX IF EXISTS ix_kb_qa_embedding_ivfflat")
    op.drop_index("ix_kb_chunks_chunk_id", table_name="kb_chunks")
    op.drop_index("ix_kb_chunks_doc", table_name="kb_chunks")
    op.drop_table("kb_chunks")
    op.drop_index("ix_kb_qa_question_lemmas", table_name="kb_qa")
    op.drop_index("ix_kb_qa_question", table_name="kb_qa")
    op.drop_index("ix_kb_qa_doc", table_name="kb_qa")
    op.drop_table("kb_qa")
