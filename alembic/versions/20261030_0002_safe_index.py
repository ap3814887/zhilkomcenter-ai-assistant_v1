"""Версия базы знаний и точный поиск по небольшому корпусу."""
from alembic import op
import sqlalchemy as sa

revision = "20261030_0002"
down_revision = "20260401_0001"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("DROP INDEX IF EXISTS ix_kb_qa_embedding_ivfflat")
    op.execute("DROP INDEX IF EXISTS ix_kb_chunks_embedding_ivfflat")
    op.create_table("kb_index_state",
                    sa.Column("id", sa.Integer(), primary_key=True),
                    sa.Column("fingerprint", sa.String(64), nullable=False))


def downgrade():
    op.drop_table("kb_index_state")
    op.execute("CREATE INDEX ix_kb_qa_embedding_ivfflat ON kb_qa USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)")
    op.execute("CREATE INDEX ix_kb_chunks_embedding_ivfflat ON kb_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)")
