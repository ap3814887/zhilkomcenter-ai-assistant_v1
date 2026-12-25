BEGIN;

CREATE TABLE alembic_version (
    version_num VARCHAR(32) NOT NULL, 
    CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num)
);

-- Running upgrade  -> 20260401_0001

CREATE EXTENSION IF NOT EXISTS vector;

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE kb_qa (
    id SERIAL NOT NULL, 
    doc VARCHAR(255) NOT NULL, 
    question TEXT NOT NULL, 
    answer TEXT NOT NULL, 
    question_lemmas TEXT NOT NULL, 
    embedding VECTOR(312) NOT NULL, 
    PRIMARY KEY (id), 
    CONSTRAINT uq_doc_question UNIQUE (doc, question)
);

CREATE INDEX ix_kb_qa_doc ON kb_qa (doc);

CREATE INDEX ix_kb_qa_question ON kb_qa (question);

CREATE INDEX ix_kb_qa_question_lemmas ON kb_qa (question_lemmas);

CREATE TABLE kb_chunks (
    id SERIAL NOT NULL, 
    doc VARCHAR(255) NOT NULL, 
    chunk_id INTEGER NOT NULL, 
    text TEXT NOT NULL, 
    embedding VECTOR(312) NOT NULL, 
    PRIMARY KEY (id)
);

CREATE INDEX ix_kb_chunks_doc ON kb_chunks (doc);

CREATE INDEX ix_kb_chunks_chunk_id ON kb_chunks (chunk_id);

CREATE INDEX IF NOT EXISTS ix_kb_qa_embedding_ivfflat ON kb_qa USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE INDEX IF NOT EXISTS ix_kb_chunks_embedding_ivfflat ON kb_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE INDEX IF NOT EXISTS ix_kb_qa_question_trgm ON kb_qa USING gin (question gin_trgm_ops);

INSERT INTO alembic_version (version_num) VALUES ('20260401_0001') RETURNING alembic_version.version_num;

-- Running upgrade 20260401_0001 -> 20261030_0002

DROP INDEX IF EXISTS ix_kb_qa_embedding_ivfflat;

DROP INDEX IF EXISTS ix_kb_chunks_embedding_ivfflat;

CREATE TABLE kb_index_state (
    id SERIAL NOT NULL, 
    fingerprint VARCHAR(64) NOT NULL, 
    PRIMARY KEY (id)
);

UPDATE alembic_version SET version_num='20261030_0002' WHERE alembic_version.version_num = '20260401_0001';

COMMIT;

