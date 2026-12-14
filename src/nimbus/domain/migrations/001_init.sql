CREATE TABLE identities (
    namespace text NOT NULL,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    role text NOT NULL CHECK (role IN ('user', 'operator')),
    PRIMARY KEY (namespace, user_id)
);

CREATE TABLE accounts (
    namespace text NOT NULL,
    tenant_id text NOT NULL,
    name text NOT NULL,
    plan text NOT NULL,
    region text NOT NULL,
    storage_used_gib numeric NOT NULL,
    storage_limit_gib numeric NOT NULL,
    PRIMARY KEY (namespace, tenant_id)
);

CREATE TABLE service_statuses (
    namespace text NOT NULL,
    service_id text NOT NULL,
    region text NOT NULL,
    status text NOT NULL,
    incident_id text,
    description text NOT NULL,
    PRIMARY KEY (namespace, service_id, region)
);

CREATE TABLE tickets (
    namespace text NOT NULL,
    ticket_id text NOT NULL,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL,
    status text NOT NULL,
    origin text NOT NULL DEFAULT 'seed',
    idempotency_key text,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (namespace, ticket_id)
);

CREATE TABLE ticket_counters (
    namespace text PRIMARY KEY,
    next_value integer NOT NULL
);

CREATE TABLE idempotency_records (
    namespace text NOT NULL,
    tenant_id text NOT NULL,
    idempotency_key text NOT NULL,
    user_id text NOT NULL,
    request_hash text NOT NULL,
    status_code integer NOT NULL,
    response jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (namespace, tenant_id, idempotency_key)
);

CREATE TABLE faults (
    namespace text NOT NULL,
    fault_type text NOT NULL,
    remaining integer NOT NULL,
    params jsonb NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (namespace, fault_type)
);
