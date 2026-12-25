"""Индекс по выражению точного поиска в QARepository."""
from alembic import op

revision = "20261125_0003"
down_revision = "20261030_0002"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE INDEX ix_kb_qa_normalized_question ON kb_qa (
            btrim(regexp_replace(
                regexp_replace(replace(lower(question), 'ё', 'е'), '[^0-9a-zа-яе]+', ' ', 'g'),
                '[[:space:]]+', ' ', 'g'
            )), doc, id
        )
    """)


def downgrade():
    op.drop_index("ix_kb_qa_normalized_question", table_name="kb_qa")
