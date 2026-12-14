CREATE TABLE kb_documents (
    corpus text NOT NULL,
    document_id text NOT NULL,
    version integer NOT NULL,
    title text NOT NULL,
    text text NOT NULL,
    scope text NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
    tenant_id text,
    status text NOT NULL,
    source_kind text NOT NULL,
    content_hash text NOT NULL,
    active boolean NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (corpus, document_id, version)
);

CREATE UNIQUE INDEX kb_documents_one_active ON kb_documents (corpus, document_id) WHERE active;

CREATE TABLE kb_chunks (
    chunk_id text PRIMARY KEY,
    point_id uuid NOT NULL UNIQUE,
    corpus text NOT NULL,
    document_id text NOT NULL,
    version integer NOT NULL,
    chunk_no integer NOT NULL,
    text text NOT NULL,
    char_start integer NOT NULL,
    char_end integer NOT NULL,
    active boolean NOT NULL,
    index_params text NOT NULL,
    FOREIGN KEY (corpus, document_id, version) REFERENCES kb_documents (corpus, document_id, version)
);

CREATE TABLE kb_index_state (
    corpus text PRIMARY KEY,
    index_version text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE conversations (
    conversation_id text NOT NULL,
    namespace text NOT NULL,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (namespace, conversation_id)
);

CREATE TABLE requests (
    request_id text PRIMARY KEY,
    namespace text NOT NULL,
    conversation_id text NOT NULL,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    role text NOT NULL,
    user_text text NOT NULL,
    content_hash text NOT NULL,
    idempotency_key text,
    attempt integer NOT NULL DEFAULT 1,
    state text NOT NULL,
    state_reason text,
    config_name text NOT NULL,
    config_version text NOT NULL,
    prompt_version text NOT NULL,
    tool_schema_version text NOT NULL,
    index_version text,
    model text NOT NULL,
    git_commit text,
    trace_id text,
    answer text,
    sources jsonb NOT NULL DEFAULT '[]'::jsonb,
    metrics jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    FOREIGN KEY (namespace, conversation_id) REFERENCES conversations (namespace, conversation_id)
);

CREATE INDEX requests_conversation ON requests (namespace, conversation_id, created_at);
CREATE UNIQUE INDEX requests_one_running ON requests (namespace, conversation_id) WHERE state = 'running';
CREATE UNIQUE INDEX requests_idempotency ON requests (namespace, conversation_id, idempotency_key, attempt)
    WHERE idempotency_key IS NOT NULL;

CREATE TABLE messages (
    message_id bigserial PRIMARY KEY,
    namespace text NOT NULL,
    conversation_id text NOT NULL,
    request_id text REFERENCES requests (request_id),
    role text NOT NULL CHECK (role IN ('user', 'assistant')),
    content text NOT NULL,
    status text NOT NULL CHECK (status IN ('completed', 'incomplete')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX messages_conversation ON messages (namespace, conversation_id, message_id);

CREATE TABLE tool_calls (
    id bigserial PRIMARY KEY,
    request_id text REFERENCES requests (request_id),
    proposal_id text,
    namespace text NOT NULL,
    user_id text NOT NULL,
    step integer NOT NULL,
    origin text NOT NULL,
    name text NOT NULL,
    arguments jsonb,
    status text NOT NULL,
    error_code text,
    result jsonb,
    duration_ms double precision,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX tool_calls_request ON tool_calls (request_id);

CREATE TABLE llm_calls (
    id bigserial PRIMARY KEY,
    request_id text NOT NULL REFERENCES requests (request_id),
    step integer NOT NULL,
    attempt integer NOT NULL,
    model text NOT NULL,
    prompt_version text NOT NULL,
    params jsonb NOT NULL,
    status text NOT NULL,
    error text,
    finish_reason text,
    input_tokens integer,
    output_tokens integer,
    tokens_estimated boolean NOT NULL DEFAULT false,
    ttft_ms double precision,
    duration_ms double precision,
    cost double precision,
    cost_note text,
    context_snapshot jsonb,
    output_text text,
    output_tool_calls jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX llm_calls_request ON llm_calls (request_id);

CREATE TABLE retrievals (
    id bigserial PRIMARY KEY,
    request_id text NOT NULL REFERENCES requests (request_id),
    origin text NOT NULL,
    query text NOT NULL,
    mode text NOT NULL,
    backend text NOT NULL,
    filters jsonb NOT NULL,
    index_version text,
    candidates jsonb NOT NULL,
    selected jsonb NOT NULL,
    dropped jsonb NOT NULL,
    guard jsonb NOT NULL,
    duration_ms double precision,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX retrievals_request ON retrievals (request_id);

CREATE TABLE memory_facts (
    memory_id uuid PRIMARY KEY,
    namespace text NOT NULL,
    owner_user_id text NOT NULL,
    tenant_id text NOT NULL,
    key text NOT NULL,
    value text NOT NULL,
    version integer NOT NULL,
    deleted boolean NOT NULL DEFAULT false,
    indexed_version integer,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (namespace, owner_user_id, key)
);

CREATE TABLE memory_reads (
    id bigserial PRIMARY KEY,
    request_id text NOT NULL REFERENCES requests (request_id),
    backend text NOT NULL,
    candidates jsonb NOT NULL,
    accepted jsonb NOT NULL,
    rejected jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE proposals (
    proposal_id text PRIMARY KEY,
    namespace text NOT NULL,
    conversation_id text NOT NULL,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    request_id text REFERENCES requests (request_id),
    previous_proposal_id text,
    status text NOT NULL,
    status_reason text,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL,
    content_hash text NOT NULL,
    ticket_id text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX proposals_conversation ON proposals (namespace, conversation_id, created_at);

CREATE TABLE confirmations (
    namespace text NOT NULL,
    user_id text NOT NULL,
    idempotency_key text NOT NULL,
    proposal_id text NOT NULL REFERENCES proposals (proposal_id),
    content_hash text NOT NULL,
    status text NOT NULL,
    ticket_id text,
    response jsonb,
    attempts integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (namespace, user_id, idempotency_key)
);
