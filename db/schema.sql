-- Ingot Miner Database Schema

CREATE TABLE IF NOT EXISTS experiments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy        TEXT NOT NULL,
    config_json     TEXT NOT NULL DEFAULT '{}',
    status          TEXT NOT NULL DEFAULT 'running'
                    CHECK (status IN ('running', 'completed', 'failed', 'cancelled')),
    parent_id       INTEGER REFERENCES experiments(id),
    base_gguf       TEXT,
    output_path     TEXT,
    train_kl        REAL,
    holdout_kl      REAL,
    smoke_kl        REAL,
    codes_flipped   INTEGER,
    gpu_hours       REAL DEFAULT 0,
    gpu_cost        REAL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at     TEXT
);

CREATE TABLE IF NOT EXISTS king_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    king_name       TEXT NOT NULL,
    king_kl         REAL NOT NULL,
    domain_kls_json TEXT NOT NULL DEFAULT '{}',
    observed_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS submissions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id   INTEGER NOT NULL REFERENCES experiments(id),
    hotkey          TEXT NOT NULL,
    model_path      TEXT NOT NULL,
    smoke_kl        REAL NOT NULL,
    king_kl_at_submit REAL NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'activating', 'uploading', 'ready', 'won', 'lost', 'error')),
    error_msg       TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at     TEXT
);

CREATE TABLE IF NOT EXISTS agent_state (
    agent_name      TEXT PRIMARY KEY,
    state_json      TEXT NOT NULL DEFAULT '{}',
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Indices for common queries
CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status);
CREATE INDEX IF NOT EXISTS idx_experiments_strategy ON experiments(strategy);
CREATE INDEX IF NOT EXISTS idx_king_history_observed ON king_history(observed_at);
CREATE INDEX IF NOT EXISTS idx_submissions_status ON submissions(status);
