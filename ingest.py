"""Fetch CS internships from Greenhouse, Lever and Ashby and save them to SQLite.

Usage:  python ingest.py

Steps for each company in config.toml:
  1. fetch all postings from the public board API
  2. keep only CS internships (title rules below)
  3. upsert into the jobs table, skipping cross-board duplicates
  4. mark that company's jobs that are no longer listed as closed
"""

import re
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import db
from sources import ashby, greenhouse, lever

ROOT = Path(__file__).parent  # so the script works from any folder, like app.py
FETCHERS = {"greenhouse": greenhouse.fetch, "lever": lever.fetch, "ashby": ashby.fetch}

# Word boundaries so "International" or "Internal Audit" do not count as internships.
INTERN_RE = re.compile(r"\b(intern|interns|internship|co-?op)\b", re.I)
CS_RE = re.compile(
    r"\b(software|engineer(ing)?|developer|swe|data|machine learning|ml|ai|"
    r"security|backend|back-end|frontend|front-end|full[- ]?stack|infrastructure|"
    r"platform|mobile|ios|android|devops|sre|reliability|computer science|"
    r"research scientist|applied scientist|scientist)\b",
    re.I,
)
# Engineering internships that are not computer science. \b keeps "process" from matching
# "Natural Language Processing". Left out on purpose because real software roles use them:
# "quality" (Software Quality Engineer), "field" (a Field Test Engineer role that asks for
# a CS degree) and plain "supply chain" (a Supply Chain Tooling role writing Python/SQL).
EXCLUDE_RE = re.compile(
    r"\b(high school|hardware|mechanical|electrical|manufacturing|civil|chemical|"
    r"industrial|process|biomedical|aerospace|structural|supply chain engineer)\b",
    re.I,
)


def is_cs_internship(job):
    title = job["title"]
    if EXCLUDE_RE.search(title) or not CS_RE.search(title):
        return False
    return bool(INTERN_RE.search(title)) or job["is_intern_hint"]


def dedupe_key(job):
    """Same company + title + location = same job, even if posted on two boards."""
    def norm(s):
        return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
    return (norm(job["company"]), norm(job["title"]), norm(job["location"]))


def save_jobs(conn, slug, jobs, now):
    """Insert new jobs, refresh existing ones. Returns the ids that were saved."""
    seen_keys = {
        dedupe_key(row): row["id"]
        for row in conn.execute("SELECT id, company, title, location FROM jobs WHERE is_open = 1")
    }
    saved = []
    for job in jobs:
        job_id = f"{job['source']}:{slug}:{job['external_id']}"
        key = dedupe_key(job)
        if key in seen_keys and seen_keys[key] != job_id:
            continue  # the same job is already stored from another board / posting
        seen_keys[key] = job_id
        conn.execute(
            """
            INSERT INTO jobs (id, source, company, external_id, title, location, remote,
                              description, apply_url, posted_at, first_seen, last_seen, is_open)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(id) DO UPDATE SET
                company = excluded.company, title = excluded.title,
                location = excluded.location, remote = excluded.remote,
                description = excluded.description, apply_url = excluded.apply_url,
                posted_at = excluded.posted_at, last_seen = excluded.last_seen, is_open = 1
            """,
            (job_id, job["source"], job["company"], job["external_id"], job["title"],
             job["location"], int(job["remote"]), job["description"], job["apply_url"],
             job["posted_at"], now, now),
        )
        saved.append(job_id)
    return saved


def mark_closed(conn, source, slug, still_open_ids):
    """Jobs from this company's board that we did not see this run are no longer listed.

    Ids look like "source:slug:external_id". We compare the id's first characters to the
    prefix exactly (not LIKE, where "_" and "%" in a slug would act as wildcards).
    """
    prefix = f"{source}:{slug}:"
    placeholders = ",".join("?" * len(still_open_ids)) or "''"
    cursor = conn.execute(
        f"UPDATE jobs SET is_open = 0 WHERE substr(id, 1, ?) = ? AND is_open = 1 "
        f"AND id NOT IN ({placeholders})",
        (len(prefix), prefix, *still_open_ids),
    )
    return cursor.rowcount


def ingest_company(conn, source, company, fetch, now, display_name=None):
    """display_name (from config [company_names]) replaces the name the source module
    guessed, e.g. "OpenAI" instead of "Openai" for boards whose API has no company name."""
    jobs = [job for job in fetch(company) if is_cs_internship(job)]
    if display_name:
        for job in jobs:
            job["company"] = display_name
    saved = save_jobs(conn, company, jobs, now)
    closed = mark_closed(conn, source, company, saved)
    conn.commit()
    return len(saved), closed


def load_companies(config, discovered_path):
    """Merge config.toml's companies with discovered_companies.toml (from discover.py).

    Returns ({source: [slugs]}, {slug: display name}). Hand-picked config entries come
    first and win on name conflicts; a discovered slug already configured is skipped.
    """
    companies = {source: list(slugs) for source, slugs in config["companies"].items()}
    names = dict(config.get("company_names", {}))
    if discovered_path.exists():
        with open(discovered_path, "rb") as f:
            discovered = tomllib.load(f)
        for source, slugs in discovered.get("companies", {}).items():
            known = {slug.lower() for slug in companies.setdefault(source, [])}
            companies[source] += [slug for slug in slugs if slug.lower() not in known]
        names = discovered.get("company_names", {}) | names  # right side (config) wins
    return companies, names


def main():
    with open(ROOT / "config.toml", "rb") as f:
        config = tomllib.load(f)
    conn = db.connect(ROOT / config["database"]["path"])
    all_companies, names = load_companies(config, ROOT / "discovered_companies.toml")
    now = datetime.now(timezone.utc).isoformat()

    for source, companies in all_companies.items():
        for company in companies:
            try:
                saved, closed = ingest_company(conn, source, company, FETCHERS[source], now,
                                               names.get(company))
                print(f"{source:10} {company:12} {saved:3} internships, {closed} closed")
            except Exception as error:
                # A failed fetch must NOT mark that company's jobs as closed.
                print(f"{source:10} {company:12} FAILED: {error}")

    total = conn.execute("SELECT COUNT(*) FROM jobs WHERE is_open = 1").fetchone()[0]
    print(f"\n{total} open internships in the database")


if __name__ == "__main__":
    main()
