"""Ingestion tests. They use small hand-written API payloads (shaped like the real
responses checked in December 2026) so no network access is needed."""

import sqlite3

import pytest

import ingest
import db
from sources import ashby, greenhouse, html_to_text, lever, smartrecruiters, workable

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


# --- New sources, schema migration and the on_list marker (synthetic payloads) ---

WORKABLE_ROW = {"title": "Software Engineering Intern", "shortcode": "ABC", "telecommuting": False,
                "url": "https://apply.workable.com/j/ABC",
                "application_url": "https://apply.workable.com/j/ABC/apply",
                "published_on": "2026-12-21", "city": "Laramie", "state": "Wyoming",
                "country": "United States", "experience": "Internship",
                "description": "<p>Write <b>Python</b></p>"}


def test_workable_merges_one_row_per_location(monkeypatch):
    other_city = dict(WORKABLE_ROW, city="Denver", state="Colorado")
    monkeypatch.setattr(workable, "get_json",
                        lambda url: {"name": "Acme Inc", "jobs": [WORKABLE_ROW, other_city]})
    [job] = workable.fetch("acme")
    assert job["company"] == "Acme Inc" and job["is_intern_hint"]
    assert job["location"] == "Laramie, Wyoming, United States; Denver, Colorado, United States"
    assert job["description"] == "Write Python"


def test_smartrecruiters_fetches_details_only_for_wanted(monkeypatch):
    listing = {"offset": 0, "limit": 100, "totalFound": 2, "content": [
        {"id": "1", "name": "Software Intern", "company": {"name": "Acme"},
         "location": {"fullLocation": "Austin, TX, United States"},
         "typeOfEmployment": {"id": "intern"}, "releasedDate": "2026-12-01T00:00:00Z"},
        {"id": "2", "name": "Accountant", "location": {}, "typeOfEmployment": {"id": "permanent"}}]}
    details = {"postingUrl": "https://jobs.smartrecruiters.com/Acme/1-software-intern",
               "jobAd": {"sections": {"jobDescription": {"title": "Job", "text": "<p>C++</p>"}}}}
    requested = []

    def fake_get_json(url):
        requested.append(url)
        return details if url.endswith("/postings/1") else listing

    monkeypatch.setattr(smartrecruiters, "get_json", fake_get_json)
    [job] = smartrecruiters.fetch("Acme", wanted=ingest.is_cs_internship)
    assert job["description"] == "Job\nC++" and job["is_intern_hint"]
    assert job["apply_url"].endswith("1-software-intern")
    assert len(requested) == 2  # one list page + one details request


def test_connect_adds_missing_columns_to_old_database(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, title TEXT)")
    old.execute("INSERT INTO jobs VALUES ('greenhouse:acme:1', 'SWE Intern')")
    old.commit()
    old.close()
    conn = db.connect(path)
    row = conn.execute("SELECT title_only, on_list FROM jobs").fetchone()
    assert (row["title_only"], row["on_list"]) == (0, 0)
    db.connect(path).close()  # a second connect must not try to add them again


def test_title_only_saved_with_flags_and_on_list_marker(tmp_path):
    conn = db.connect(tmp_path / "jobs.db")
    ingest.save_jobs(conn, "acme", [make_job("SWE Intern", external_id="1"),
                                    make_job("Data Intern", external_id="2")], now="t1")
    ingest.save_jobs(conn, "list", [make_job("ML Intern", source="speedyapply",
                                             external_id="h1", title_only=True)], now="t1")
    assert ingest.mark_on_list(conn, ["GREENHOUSE:acme:1"]) == 1  # case-insensitive
    flags = {r["id"]: (r["title_only"], r["on_list"]) for r in db.open_jobs(conn)}
    assert flags == {"greenhouse:acme:1": (0, 1), "greenhouse:acme:2": (0, 0),
                     "speedyapply:list:h1": (1, 1)}
    ingest.mark_on_list(conn, [])  # next run: no longer on the list
    assert {r["id"] for r in db.open_jobs(conn) if r["on_list"]} == {"speedyapply:list:h1"}


def test_title_only_row_duplicating_an_api_job_is_skipped(tmp_path):
    conn = db.connect(tmp_path / "jobs.db")
    ingest.save_jobs(conn, "acme", [make_job("SWE Intern", external_id="1")], now="t1")
    saved = ingest.save_jobs(conn, "list", [make_job("SWE Intern", source="speedyapply",
                                                     external_id="h1", title_only=True)], now="t1")
    assert saved == []


def test_internships_plural_counts():
    assert ingest.is_cs_internship(make_job("Software Internships - General Application"))


# --- ingest_list end to end (synthetic SpeedyApply README, get_text replaced) ---

DISCOVERY = {"url": "https://example.com/list.md", "section": "Other"}
API_LINK = "https://job-boards.greenhouse.io/acme/jobs/1"
OTHER_LINK = "https://beta.example/careers/7"


def list_markdown(*rows):
    """A README with one "### Other" table; rows are (company, title, apply link)."""
    lines = [f'| <a href="https://example.com"><strong>{company}</strong></a> | {title} | NYC '
             f'| <a href="{link}"><img alt="Apply"></a> | 1d |' for company, title, link in rows]
    return "\n".join(["### Other", "<!-- TABLE_START -->",
                      "| Company | Position | Location | Posting | Age |", "|---|---|---|---|---|",
                      *lines, "<!-- TABLE_END -->"])


def run_list(conn, monkeypatch, markdown, covered, now="2026-12-22T00:00:00+00:00"):
    monkeypatch.setattr(ingest, "get_text", lambda url: markdown)
    ingest.ingest_list(conn, DISCOVERY, covered, now)


def open_flags(conn):
    return {r["id"]: (r["title_only"], r["on_list"]) for r in db.open_jobs(conn)}


def ingest_acme(conn, now="2026-12-22T00:00:00+00:00"):
    job = make_job("Software Engineering Intern", external_id="1")
    ingest.ingest_company(conn, "greenhouse", "acme", lambda company: [job], now)


def test_api_job_on_list_flag_set_then_reset(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "jobs.db")
    ingest_acme(conn)
    covered = {("greenhouse", "acme")}
    run_list(conn, monkeypatch, list_markdown(("Acme", "Software Engineering Intern", API_LINK)),
             covered)
    assert open_flags(conn) == {"greenhouse:acme:1": (0, 1)}  # not duplicated as title-only
    run_list(conn, monkeypatch, list_markdown(), covered)
    assert open_flags(conn) == {"greenhouse:acme:1": (0, 0)}


def test_title_only_row_closes_when_it_leaves_the_list(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "jobs.db")
    run_list(conn, monkeypatch, list_markdown(("Beta", "Software Intern", OTHER_LINK)), set())
    [(job_id, flags)] = open_flags(conn).items()
    assert job_id.startswith("speedyapply:list:") and flags == (1, 1)
    run_list(conn, monkeypatch, list_markdown(), set())
    assert open_flags(conn) == {}


def test_unreadable_list_closes_nothing(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "jobs.db")
    run_list(conn, monkeypatch, list_markdown(("Beta", "Software Intern", OTHER_LINK)), set())
    run_list(conn, monkeypatch, "no table here", set())
    assert len(open_flags(conn)) == 1


def test_failed_board_comes_in_title_only_then_api_job_replaces_it(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "jobs.db")
    markdown = list_markdown(("Acme", "Software Engineering Intern", API_LINK))
    # Run 1: the greenhouse/acme fetch failed, so the board is not covered.
    run_list(conn, monkeypatch, markdown, covered=set())
    [(job_id, flags)] = open_flags(conn).items()
    assert job_id.startswith("speedyapply:list:") and flags == (1, 1)
    # Run 2: the fetch works. The API job must be saved (the stale title-only row with the
    # same company/title/location must not block it) and the title-only row closes.
    ingest_acme(conn, now="2026-12-23T00:00:00+00:00")
    run_list(conn, monkeypatch, markdown, {("greenhouse", "acme")}, now="2026-12-23T00:00:00+00:00")
    assert open_flags(conn) == {"greenhouse:acme:1": (0, 1)}


def test_title_only_row_duplicating_api_job_skipped_in_ingest_list(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "jobs.db")
    ingest_acme(conn)
    # Same company/title/location, but the list links to a company site, not the board.
    run_list(conn, monkeypatch, list_markdown(("Acme", "Software Engineering Intern",
                                               "https://acme.example/careers/1")),
             {("greenhouse", "acme")})
    assert open_flags(conn) == {"greenhouse:acme:1": (0, 0)}
