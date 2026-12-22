"""Ingestion tests. They use small hand-written API payloads (shaped like the real
responses checked in December 2026) so no network access is needed."""

import pytest

import ingest
import db
from sources import ashby, greenhouse, html_to_text, lever

GREENHOUSE_JOB = {
    "id": 111, "title": "Software Engineering Intern (Summer 2027)",
    "absolute_url": "https://example.com/jobs/111", "location": {"name": "Remote - US"},
    "content": "&lt;p&gt;Build things in &lt;b&gt;Python&lt;/b&gt;&lt;/p&gt;",
    "first_published": "2026-11-01T10:00:00-05:00", "company_name": "Acme",
}
LEVER_JOB = {
    "id": "abc", "text": "Data Engineer", "hostedUrl": "https://jobs.lever.co/acme/abc",
    "applyUrl": "https://jobs.lever.co/acme/abc/apply", "createdAt": 1786469891368,
    "categories": {"commitment": "Internship", "allLocations": ["New York, NY"]},
    "workplaceType": "onsite", "descriptionPlain": "About the role",
    "lists": [{"text": "Requirements", "content": "<li>SQL</li>"}],
}
ASHBY_JOB = {
    "id": "xyz", "title": "Applied Scientist Intern", "location": "New York, NY",
    "secondaryLocations": [{"location": "Remote (US)"}], "employmentType": "Intern",
    "isRemote": False, "workplaceType": "Hybrid", "isListed": True,
    "publishedAt": "2026-12-19T06:47:34.720+00:00",
    "jobUrl": "https://jobs.ashbyhq.com/acme/xyz",
    "applyUrl": "https://jobs.ashbyhq.com/acme/xyz/application", "descriptionPlain": "Do research",
}


def test_html_to_text_handles_escaped_html():
    assert html_to_text(GREENHOUSE_JOB["content"]) == "Build things in Python"


def test_greenhouse_normalize():
    job = greenhouse.normalize(GREENHOUSE_JOB, "acme")
    assert job["company"] == "Acme"
    assert job["remote"] is True
    assert job["description"] == "Build things in Python"


def test_lever_normalize_uses_commitment_and_lists():
    job = lever.normalize(LEVER_JOB, "acme")
    assert job["is_intern_hint"] is True
    assert "SQL" in job["description"]
    assert job["apply_url"].endswith("/apply")
    assert job["posted_at"].startswith("2026")


def test_ashby_normalize_joins_locations():
    job = ashby.normalize(ASHBY_JOB, "acme")
    assert job["location"] == "New York, NY; Remote (US)"
    assert job["is_intern_hint"] is True


def make_job(title, hint=False, **extra):
    job = {"source": "greenhouse", "company": "Acme", "external_id": title, "title": title,
           "location": "NYC", "remote": False, "description": "", "apply_url": "u",
           "posted_at": None, "is_intern_hint": hint}
    job.update(extra)
    return job


def test_cs_internship_filter():
    assert ingest.is_cs_internship(make_job("Software Engineer Intern"))
    assert ingest.is_cs_internship(make_job("Data Engineer", hint=True))  # board says intern
    assert not ingest.is_cs_internship(make_job("Backend Engineer, Internationalisation"))
    assert not ingest.is_cs_internship(make_job("Finance Intern"))
    assert not ingest.is_cs_internship(make_job("High School Internship, Software Engineering"))
    assert not ingest.is_cs_internship(make_job("Hardware Engineer Intern"))


def test_save_dedupes_and_marks_closed(tmp_path):
    conn = db.connect(tmp_path / "jobs.db")
    a = make_job("SWE Intern", external_id="1")
    duplicate = make_job("SWE Intern", external_id="2")  # same company/title/location
    saved = ingest.save_jobs(conn, "acme", [a, duplicate], now="t1")
    assert saved == ["greenhouse:acme:1"]

    # Next run: the job is gone from the board, so it gets marked closed.
    assert ingest.mark_closed(conn, "greenhouse", "acme", still_open_ids=[]) == 1
    assert db.open_jobs(conn) == []


def test_failed_fetch_does_not_close_jobs(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "jobs.db")
    ingest.save_jobs(conn, "acme", [make_job("SWE Intern")], now="t1")

    def broken_fetch(company):
        raise OSError("network down")

    try:
        ingest.ingest_company(conn, "greenhouse", "acme", broken_fetch, now="t2")
    except OSError:
        pass
    assert len(db.open_jobs(conn)) == 1


def test_config_display_name_replaces_capitalized_slug(tmp_path):
    conn = db.connect(tmp_path / "jobs.db")

    def fetch(company):
        return [ashby.normalize(ASHBY_JOB, company)]

    ingest.ingest_company(conn, "ashby", "openai", fetch, now="t1")
    assert [job["company"] for job in db.open_jobs(conn)] == ["Openai"]  # capitalize() alone

    # The next run with a config name also fixes the job already stored.
    ingest.ingest_company(conn, "ashby", "openai", fetch, now="t2", display_name="OpenAI")
    assert [job["company"] for job in db.open_jobs(conn)] == ["OpenAI"]


def test_no_display_name_keeps_source_name(tmp_path):
    conn = db.connect(tmp_path / "jobs.db")
    ingest.ingest_company(conn, "ashby", "zoox", lambda c: [ashby.normalize(ASHBY_JOB, c)],
                          now="t1")
    assert [job["company"] for job in db.open_jobs(conn)] == ["Zoox"]


def test_mark_closed_treats_underscore_in_slug_literally(tmp_path):
    conn = db.connect(tmp_path / "jobs.db")
    # With LIKE 'greenhouse:a_b:%', "_" matches any character, so closing board "a_b"
    # would also close board "axb". The exact prefix check must leave "axb" open.
    ingest.save_jobs(conn, "a_b", [make_job("SWE Intern", external_id="1")], now="t1")
    ingest.save_jobs(conn, "axb", [make_job("Data Intern", external_id="2")], now="t1")

    assert ingest.mark_closed(conn, "greenhouse", "a_b", still_open_ids=[]) == 1
    assert [job["id"] for job in db.open_jobs(conn)] == ["greenhouse:axb:2"]


# --- Merging config.toml with discovered_companies.toml (synthetic files in tmp_path) ---

MERGE_CONFIG = {"companies": {"greenhouse": ["acme"], "lever": ["zoox"]},
                "company_names": {"zoox": "Zoox Inc"}}


def write_discovered(tmp_path):
    path = tmp_path / "discovered_companies.toml"
    path.write_text('[companies]\ngreenhouse = ["ACME", "beta"]\nlever = ["zoox", "yak"]\n'
                    'ashby = ["newco"]\n[company_names]\nzoox = "Wrong"\nyak = "Yak Co"\n',
                    encoding="utf-8")
    return path


def test_load_companies_puts_config_slugs_first_and_drops_duplicates(tmp_path):
    companies, _ = ingest.load_companies(MERGE_CONFIG, write_discovered(tmp_path))
    assert companies == {"greenhouse": ["acme", "beta"], "lever": ["zoox", "yak"],
                         "ashby": ["newco"]}


def test_load_companies_config_names_win(tmp_path):
    _, names = ingest.load_companies(MERGE_CONFIG, write_discovered(tmp_path))
    assert names == {"zoox": "Zoox Inc", "yak": "Yak Co"}


def test_load_companies_without_discovered_file_uses_config_only(tmp_path):
    companies, names = ingest.load_companies(MERGE_CONFIG, tmp_path / "missing.toml")
    assert companies == MERGE_CONFIG["companies"]
    assert names == MERGE_CONFIG["company_names"]


def test_load_companies_does_not_change_config(tmp_path):
    ingest.load_companies(MERGE_CONFIG, write_discovered(tmp_path))
    assert MERGE_CONFIG["companies"] == {"greenhouse": ["acme"], "lever": ["zoox"]}


@pytest.mark.parametrize("title", ["2027 Industrial Engineer Intern",
                                   "Process Engineering Intern",
                                   "Supply Chain Engineer Internship"])
def test_exclude_re_drops_other_engineering(title):
    assert ingest.EXCLUDE_RE.search(title)


@pytest.mark.parametrize("title", ["Natural Language Processing Intern",
                                   "Software Quality Engineer Intern",
                                   "Field Test Engineer Intern",
                                   "Supply Chain Tooling Engineer Intern"])
def test_exclude_re_keeps_software_roles(title):
    assert not ingest.EXCLUDE_RE.search(title)
