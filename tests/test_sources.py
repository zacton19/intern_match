"""Tests for the job board modules added later (Lever commitments, Workable, SmartRecruiters)
and the SpeedyApply list helpers. Every payload here is synthetic, shaped like the real
responses checked in December 2026; get_json / get_text are replaced, so nothing touches
the network."""

from datetime import datetime, timezone

import pytest

from sources import lever, smartrecruiters, speedyapply, workable

NOW = datetime(2026, 12, 22, tzinfo=timezone.utc)


# --- Lever: commitment spellings --------------------------------------------

@pytest.mark.parametrize("commitment, expected", [
    ("Internship", True), ("intern", True), ("Intern/Co-op", True), ("Co-op", True),
    ("Summer Interns", True), ("Full-time", False), ("International", False),
    ("", False), (None, False)])
def test_lever_intern_hint_from_commitment(commitment, expected):
    raw = {"id": "a", "text": "Data Engineer", "hostedUrl": "https://jobs.lever.co/acme/a",
           "categories": {"commitment": commitment}}
    assert lever.normalize(raw, "acme")["is_intern_hint"] is expected


def test_lever_eu_jobs_get_their_own_source(monkeypatch):
    raw = {"id": "a", "text": "SWE Intern", "hostedUrl": "https://jobs.eu.lever.co/acme/a"}
    urls = []
    monkeypatch.setattr(lever, "get_json", lambda url: urls.append(url) or [raw])
    [job] = lever.fetch_eu("acme")
    assert job["source"] == "lever_eu" and urls[0].startswith("https://api.eu.lever.co/")


# --- Workable ----------------------------------------------------------------

WORKABLE_JOB = {"title": " Software Intern ", "shortcode": "XY1", "telecommuting": True,
                "url": "https://apply.workable.com/j/XY1", "application_url": "",
                "published_on": "2026-12-20", "city": "Austin", "state": "Texas",
                "country": "United States", "experience": "Internship",
                "description": "<p>Use <strong>Go</strong> &amp; SQL</p>"}


def test_workable_normalize_fields():
    job = workable.normalize(WORKABLE_JOB, "Acme")
    assert job["title"] == "Software Intern" and job["remote"] is True
    assert job["description"] == "Use Go & SQL"
    assert job["is_intern_hint"] is True
    assert job["apply_url"] == "https://apply.workable.com/j/XY1"  # empty application_url


def test_workable_non_intern_experience_is_no_hint():
    assert not workable.normalize(dict(WORKABLE_JOB, experience="Entry level"), "A")["is_intern_hint"]


def test_workable_fetch_merges_shortcodes_and_skips_repeated_location(monkeypatch):
    rows = [WORKABLE_JOB, dict(WORKABLE_JOB, city="Boston", state="Massachusetts"),
            WORKABLE_JOB, dict(WORKABLE_JOB, shortcode="ZZ9", title="Data Intern")]
    monkeypatch.setattr(workable, "get_json", lambda url: {"name": "Acme", "jobs": rows})
    jobs = workable.fetch("acme")
    assert [j["external_id"] for j in jobs] == ["XY1", "ZZ9"]
    assert jobs[0]["location"] == "Austin, Texas, United States; Boston, Massachusetts, United States"


# --- SmartRecruiters ---------------------------------------------------------

def posting(n, name, employment="intern"):
    return {"id": str(n), "name": name, "location": {"city": "Austin", "country": "us"},
            "typeOfEmployment": {"id": employment}}


def test_smartrecruiters_pages_and_only_details_wanted(monkeypatch):
    pages = {0: {"totalFound": 3, "content": [posting(1, "Software Intern"),
                                              posting(2, "Chef", "permanent")]},
             2: {"totalFound": 3, "content": [posting(3, "Data Intern")]}}
    details = {"postingUrl": "https://jobs.smartrecruiters.com/Acme/3-data-intern",
               "jobAd": {"sections": {
                   "companyDescription": {"title": "About us", "text": "<p>We build</p>"},
                   "jobDescription": {"title": "The job", "text": "<p>Write SQL</p>"},
                   "qualifications": {"title": "Needed", "text": ""}}}}
    requested = []

    def fake_get_json(url):
        requested.append(url)
        if "/postings/" in url:
            return details
        return pages[int(url.split("offset=")[1])]

    monkeypatch.setattr(smartrecruiters, "get_json", fake_get_json)
    jobs = smartrecruiters.fetch("Acme", wanted=lambda job: job["is_intern_hint"])
    assert [j["external_id"] for j in jobs] == ["1", "3"]
    assert [u for u in requested if "/postings/" in u] == [
        smartrecruiters.DETAIL_URL.format(company="Acme", id="1"),
        smartrecruiters.DETAIL_URL.format(company="Acme", id="3")]
    assert sum("offset=" in u for u in requested) == 2  # stopped at totalFound
    assert jobs[0]["description"] == "About us\nWe build\nThe job\nWrite SQL"
    assert jobs[0]["location"] == "Austin, US"


def test_smartrecruiters_stops_on_empty_page(monkeypatch):
    monkeypatch.setattr(smartrecruiters, "get_json",
                        lambda url: {"totalFound": 99, "content": []})
    assert smartrecruiters.fetch("Acme") == []


def test_smartrecruiters_intern_hint_from_type_of_employment():
    assert smartrecruiters.normalize(posting(1, "X"), "Acme")["is_intern_hint"]
    assert not smartrecruiters.normalize(posting(1, "X", "permanent"), "Acme")["is_intern_hint"]


# --- SpeedyApply list ---------------------------------------------------------

def table_row(company, url, age="1d", title="SWE Intern", location="NYC"):
    return (f'| <a href="https://example.com"><strong>{company}</strong></a> | {title} '
            f'| {location} | <a href="{url}"><img alt="Apply"></a> | {age} |')


def readme(other_rows, faang_rows=()):
    def section(name, rows):
        return [f"### {name}", "<!-- TABLE_START -->",
                "| Company | Position | Location | Posting | Age |", "|---|---|---|---|---|",
                *rows, "<!-- TABLE_END -->", ""]
    return "\n".join(section("FAANG+", faang_rows) + section("Other", other_rows))


def test_parse_rows_reads_only_the_other_section():
    markdown = readme([table_row("Small Co", "https://small.example/apply")],
                      [table_row("Big Co", "https://big.example/apply")])
    assert [r["company"] for r in speedyapply.parse_rows(markdown, "Other")] == ["Small Co"]


@pytest.mark.parametrize("url, expected", [
    ("https://job-boards.greenhouse.io/acme/jobs/1", ("greenhouse", "acme")),
    ("https://jobs.lever.co/acme/u-1", ("lever", "acme")),
    ("https://jobs.eu.lever.co/acme/u-1", ("lever_eu", "acme")),
    ("https://jobs.ashbyhq.com/acme/u-1", ("ashby", "acme")),
    ("https://apply.workable.com/acme/j/AB1/", ("workable", "acme")),
    ("https://jobs.smartrecruiters.com/Acme/1-intern", ("smartrecruiters", "Acme")),
    ("https://acme.wd1.myworkdayjobs.com/en-US/careers/job/1", None),
    ("https://careers-acme.icims.com/jobs/1/intern/job", None),
])
def test_slug_from_url_all_sources(url, expected):
    assert speedyapply.slug_from_url(url) == expected


@pytest.mark.parametrize("source, url, external_id", [
    ("greenhouse", "https://job-boards.greenhouse.io/acme/jobs/111", "111"),
    ("lever", "https://jobs.lever.co/acme/abc/apply", "abc"),
    ("ashby", "https://jobs.ashbyhq.com/acme/xyz/application", "xyz"),
    ("workable", "https://apply.workable.com/acme/j/XY1/", "XY1"),
    ("smartrecruiters", "https://jobs.smartrecruiters.com/acme/744-swe-intern", "744"),
])
def test_job_id_from_url_matches_ingest_id(source, url, external_id):
    # ingest.save_jobs stores f"{source}:{slug}:{external_id}" with the board's own id.
    assert speedyapply.job_id_from_url(url) == f"{source}:acme:{external_id}"


@pytest.mark.parametrize("age, expected", [
    ("2d", "2026-12-20T00:00:00+00:00"), ("3h", "2026-12-21T21:00:00+00:00"),
    ("1w", "2026-12-15T00:00:00+00:00"), ("1mo", "2026-11-22T00:00:00+00:00"),
    (" 2D ", "2026-12-20T00:00:00+00:00"), ("yesterday", None), ("2y", None), ("d2", None)])
def test_posted_at_from_age(age, expected):
    assert speedyapply.posted_at_from_age(age, NOW) == expected


def test_title_only_jobs_skip_covered_boards_case_insensitively():
    rows = speedyapply.parse_rows(readme([
        table_row("Acme", "https://jobs.lever.co/Acme/u-1"),
        table_row("Beta", "https://jobs.lever.co/beta/u-2"),
        table_row("Gamma", "https://gamma.example/careers/9")]), "Other")
    jobs = speedyapply.title_only_jobs(rows, {("lever", "acme")}, NOW)
    assert [j["company"] for j in jobs] == ["Beta", "Gamma"]  # Beta's board was not fetched


def test_title_only_job_fields():
    row = {"company": "Gamma", "title": "SWE Intern", "location": "Remote, US",
           "apply_url": "https://gamma.example/careers/9", "age": "2d"}
    job = speedyapply.title_only_job(row, NOW)
    assert job["external_id"] == speedyapply.title_only_job(dict(row, age="5d"), NOW)["external_id"]
    assert job["external_id"] != speedyapply.title_only_job(
        dict(row, apply_url="https://gamma.example/careers/10"), NOW)["external_id"]
    assert job["description"] == "" and job["title_only"] is True
    assert job["source"] == "speedyapply" and job["remote"] is True
    assert job["posted_at"] == "2026-12-20T00:00:00+00:00"
