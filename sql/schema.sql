-- Authoritative PostgreSQL 16 + pgvector + tsvector schema for hardened-doc-rag.
-- Hard boundary: quarantined or unindexed pages in doc_staging can NEVER enter document_chunks.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS doc_staging (
    staging_id        UUID PRIMARY KEY,
    doc_id            TEXT NOT NULL,
    page_number       INTEGER NOT NULL CHECK (page_number >= 0), -- 0 = whole-PDF container failure
    domain            TEXT NOT NULL,
    profile           TEXT NOT NULL DEFAULT 'v3_hardened'
                      CHECK (profile IN ('v1_naive', 'v2_hybrid_table', 'v3_hardened')),
    file_sha256       CHAR(64) NOT NULL,
    content_sha256    CHAR(64) NOT NULL,
    status            TEXT NOT NULL
                      CHECK (status IN ('PENDING', 'CLEANED', 'QUARANTINED', 'INDEXED')),
    quarantine_reason TEXT,
    quarantine_detail TEXT,
    cleaned_markdown  TEXT,
    minhash_signature BYTEA,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT uq_staging_id_status UNIQUE (staging_id, status),
    CONSTRAINT uq_staging_doc_page UNIQUE (profile, domain, doc_id, page_number),

    -- Structural quarantine invariant: QUARANTINED rows never carry cleaned_markdown
    -- and always carry a reason; non-QUARANTINED rows never carry a quarantine_reason.
    CONSTRAINT chk_quarantine_shape CHECK (
        (status = 'QUARANTINED' AND quarantine_reason IS NOT NULL AND cleaned_markdown IS NULL)
        OR
        (status <> 'QUARANTINED' AND quarantine_reason IS NULL)
    ),
    -- Only extracted pages (>= 1) with validated markdown can be CLEANED or INDEXED.
    CONSTRAINT chk_cleaned_or_indexed_markdown CHECK (
        (status IN ('CLEANED', 'INDEXED') AND page_number >= 1 AND cleaned_markdown IS NOT NULL)
        OR
        (status IN ('PENDING', 'QUARANTINED'))
    )
);

DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'doc_staging'::regclass
          AND conname = 'uq_staging_doc_page'
          AND pg_get_constraintdef(oid) NOT LIKE '%domain%'
    ) THEN
        ALTER TABLE doc_staging DROP CONSTRAINT uq_staging_doc_page;
        ALTER TABLE doc_staging ADD CONSTRAINT uq_staging_doc_page UNIQUE (profile, domain, doc_id, page_number);
    END IF;

    IF EXISTS (
        SELECT 1
        FROM pg_indexes
        WHERE schemaname = current_schema()
          AND tablename = 'doc_staging'
          AND indexname = 'idx_staging_exact_dedup'
          AND indexdef NOT LIKE '%domain%'
    ) THEN
        DROP INDEX idx_staging_exact_dedup;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_staging_exact_dedup
    ON doc_staging (profile, domain, content_sha256)
    WHERE status = 'INDEXED';

CREATE INDEX IF NOT EXISTS idx_staging_lsh_hydration
    ON doc_staging (profile, domain)
    WHERE status = 'INDEXED' AND minhash_signature IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_staging_quarantine_audit
    ON doc_staging (profile, domain, quarantine_reason)
    WHERE status = 'QUARANTINED';


CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id       UUID PRIMARY KEY,
    staging_id     UUID NOT NULL,
    -- Generated column locked to 'INDEXED' + composite FK makes it physically impossible
    -- to attach a chunk to a PENDING, CLEANED, or QUARANTINED doc_staging row.
    staging_status TEXT NOT NULL GENERATED ALWAYS AS ('INDEXED') STORED,
    doc_id         TEXT NOT NULL,
    page_number    INTEGER NOT NULL CHECK (page_number >= 1),
    chunk_index    INTEGER NOT NULL CHECK (chunk_index >= 0),
    domain         TEXT NOT NULL,
    profile        TEXT NOT NULL DEFAULT 'v3_hardened'
                   CHECK (profile IN ('v1_naive', 'v2_hybrid_table', 'v3_hardened')),
    has_table      BOOLEAN NOT NULL,
    content        TEXT NOT NULL CHECK (length(content) > 0),
    embedding      vector(1536) NOT NULL,
    content_tsv    tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT fk_chunks_indexed_staging
        FOREIGN KEY (staging_id, staging_status)
        REFERENCES doc_staging (staging_id, status)
        ON DELETE CASCADE,
    CONSTRAINT uq_chunk_order UNIQUE (staging_id, chunk_index)
);

DO $$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM pg_indexes
        WHERE schemaname = current_schema()
          AND tablename = 'document_chunks'
          AND indexname = 'idx_chunks_embedding_hnsw'
          AND indexdef NOT LIKE '%halfvec%'
    ) THEN
        DROP INDEX idx_chunks_embedding_hnsw;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON document_chunks USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_filter
    ON document_chunks (profile, domain, doc_id, page_number);
