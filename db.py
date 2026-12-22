"""SQLite storage for jobs and cached job embeddings."""

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,   -- "source:board_slug:external_id"
    source      TEXT NOT NULL,      -- greenhouse | lever | lever_eu | ashby | workable |
                                    -- smartrecruiters | speedyapply (title only)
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
    is_open     INTEGER NOT NULL DEFAULT 1,
    title_only  INTEGER NOT NULL DEFAULT 0,  -- 1: only the SpeedyApply table row, no description
    on_list     INTEGER NOT NULL DEFAULT 0   -- 1: the job appears on the SpeedyApply list
);

CREATE TABLE IF NOT EXISTS embeddings (
    job_id    TEXT PRIMARY KEY REFERENCES jobs(id),
    text_hash TEXT NOT NULL,        -- recompute only when the job text changes
    vector    BLOB NOT NULL         -- float32 bytes
);
"""


# Columns added after the first version. CREATE TABLE IF NOT EXISTS leaves an existing
# table as it is, so connect() adds any that an older database file is missing.
ADDED_COLUMNS = {
    "title_only": "INTEGER NOT NULL DEFAULT 0",
    "on_list": "INTEGER NOT NULL DEFAULT 0",
}


def connect(path):
    """Open the database, creating the file and tables (or missing columns) if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
    for name, definition in ADDED_COLUMNS.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")
    conn.commit()
    return conn


def open_jobs(conn):
    """All jobs that were still listed on the last ingestion run."""
    return conn.execute("SELECT * FROM jobs WHERE is_open = 1").fetchall()
