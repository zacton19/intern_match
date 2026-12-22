"""SQLite storage for jobs and cached job embeddings."""

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,   -- "source:board_slug:external_id"
    source      TEXT NOT NULL,      -- greenhouse | lever | ashby
    company     TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title       TEXT NOT NULL,
    location    TEXT,
    remote      INTEGER NOT NULL DEFAULT 0,
    description TEXT,
    apply_url   TEXT NOT NULL,
    posted_at   TEXT,
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL,
    is_open     INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS embeddings (
    job_id    TEXT PRIMARY KEY REFERENCES jobs(id),
    text_hash TEXT NOT NULL,        -- recompute only when the job text changes
    vector    BLOB NOT NULL         -- float32 bytes
);
"""


def connect(path):
    """Open the database, creating the file and tables if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def open_jobs(conn):
    """All jobs that were still listed on the last ingestion run."""
    return conn.execute("SELECT * FROM jobs WHERE is_open = 1").fetchall()
