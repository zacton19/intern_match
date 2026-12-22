"""Web page tests using Flask's test client. Every job and resume here is synthetic (written
for these tests), the database is a temporary file, and the sentence-transformers model is
replaced by a tiny fake encoder, so no network access or model download is needed."""

import hashlib
import io
import re
import sqlite3

import numpy as np
import pymupdf
import pytest

import app as app_module
import db
import matching
from matching import tokenize

RESUME_TEXT = ("Jane Doe\nEducation\nB.S. Computer Science, Expected May 2027\n"
               "Experience\nBuilt REST APIs in Python and SQL at a startup.\n"
               "Projects\nA React web app.\n")


class FakeModel:
    """Stands in for SentenceTransformer: a bag-of-words vector over 64 hashed buckets
    (same idea as the fake in test_matching.py)."""

    def _vector(self, text):
        vector = np.zeros(64, dtype=np.float32)
        for token in tokenize(text):
            vector[hashlib.sha256(token.encode()).digest()[0] % 64] += 1
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            return self._vector(texts)
        return np.array([self._vector(t) for t in texts])


def make_job(job_id, title, description, source="greenhouse", location="New York, NY",
             remote=0, is_open=1):
    """A row for the `jobs` table."""
    return {"id": job_id, "source": source, "company": "Acme", "external_id": job_id[-1],
            "title": title, "location": location, "remote": remote,
            "description": description, "apply_url": f"https://example.com/apply/{job_id[-1]}",
            "posted_at": None, "first_seen": "2026-12-01", "last_seen": "2026-12-01",
            "is_open": is_open}


JOBS = [
    make_job("greenhouse:acme:1", "Backend Intern",
             "Build REST APIs in Python and SQL. Graduating in 2027."),
    make_job("lever:acme:2", "iOS Intern", "Write Swift and Kotlin mobile apps.", source="lever"),
    make_job("ashby:acme:3", "Data Intern", "Python, Spark and Kubernetes pipelines.",
             source="ashby"),
]


def make_pdf(text):
    """A one-page PDF containing `text`, built in memory."""
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def insert_jobs(path, jobs):
    conn = db.connect(path)
    for job in jobs:
        conn.execute(f"INSERT INTO jobs ({', '.join(job)}) VALUES ({', '.join('?' * len(job))})",
                     list(job.values()))
    conn.commit()
    conn.close()


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "jobs.db"
    insert_jobs(path, JOBS)
    monkeypatch.setattr(app_module, "DB_PATH", path)
    monkeypatch.setattr(matching, "get_model", lambda: FakeModel())
    return path


@pytest.fixture
def client(db_path):
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def upload(client, data, filename="resume.pdf"):
    return client.post("/review", data={"resume": (io.BytesIO(data), filename)},
                       content_type="multipart/form-data")


def results_form(**overrides):
    form = {"text": RESUME_TEXT, "skills": "python, sql, react", "grad_year": "2027",
            "grad_month": "5", "experience": "", "projects": "", "locations": "",
            "remote_ok": "on", "work_auth": "citizen"}
    form.update(overrides)
    return form


# --- Upload page ------------------------------------------------------------


def test_index_shows_drop_zone_and_button(client):
    html = client.get("/").get_data(as_text=True)
    assert 'class="dropzone"' in html
    assert 'type="file"' in html
    assert "Find matches" in html


# --- Upload rejections ------------------------------------------------------


def test_review_without_file_asks_for_pdf(client):
    response = client.post("/review", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "Please choose a PDF resume first." in response.get_data(as_text=True)


def test_review_rejects_txt_file(client):
    response = upload(client, b"%PDF-1.7 hello", filename="resume.txt")
    assert response.status_code == 400
    assert "doesn&#39;t look like a PDF" in response.get_data(as_text=True)


def test_review_rejects_renamed_non_pdf(client):
    response = upload(client, b"just some text, not a pdf")
    assert response.status_code == 400
    assert "doesn&#39;t look like a PDF" in response.get_data(as_text=True)


def test_review_rejects_corrupt_pdf(client):
    response = upload(client, b"%PDF-1.7\nthis is garbage\x00\xff")
    assert response.status_code == 400
    assert "couldn&#39;t read that PDF" in response.get_data(as_text=True)


def test_review_rejects_pdf_without_text(client):
    response = upload(client, make_pdf(""))
    assert response.status_code == 400
    assert "found no text" in response.get_data(as_text=True)


def test_review_rejects_file_over_5_mb(client):
    big = b"%PDF-1.7\n" + b"0" * (5 * 1024 * 1024 + 1)
    response = upload(client, big)
    assert response.status_code == 413
    assert "over 5 MB" in response.get_data(as_text=True)


# --- Review page ------------------------------------------------------------


@pytest.fixture
def review_html(client):
    response = upload(client, make_pdf(RESUME_TEXT))
    assert response.status_code == 200
    return response.get_data(as_text=True)


def test_review_shows_parsed_skills(review_html):
    skills = re.search(r'name="skills" value="([^"]*)"', review_html).group(1)
    assert "python" in skills.lower() and "sql" in skills.lower()


def test_review_shows_grad_year(review_html):
    assert 'name="grad_year" min="2000" max="2100" value="2027"' in review_html


def test_review_work_auth_has_no_silent_default(review_html):
    assert '<select name="work_auth" required>' in review_html
    assert '<option value="" selected disabled>Choose…</option>' in review_html


def test_review_offers_four_work_auth_options(review_html):
    for value in ["citizen", "permanent_resident", "needs_sponsorship", "other"]:
        assert f'<option value="{value}">' in review_html


def test_review_carries_text_in_hidden_field(review_html):
    hidden = re.search(r'<input type="hidden" name="text" value="([^"]*)"', review_html)
    assert hidden and "REST APIs" in hidden.group(1)


# --- Resume is never stored -------------------------------------------------


def file_listing(*folders):
    """Every file under the folders, skipping caches and hidden tool folders (.venv, .git,
    browser-tool output) that other programs may change while the tests run."""
    return {path for folder in folders for path in folder.rglob("*")
            if not any(part.startswith(".") or part == "__pycache__"
                       for part in path.relative_to(folder).parts)}


def test_uploaded_resume_is_not_stored(client, db_path):
    folders = [app_module.ROOT, db_path.parent]
    before = file_listing(*folders)
    upload(client, make_pdf(RESUME_TEXT))
    client.post("/results", data=results_form())
    assert file_listing(*folders) == before

    conn = sqlite3.connect(db_path)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"jobs", "embeddings"}
    for table in tables:
        for row in conn.execute(f"SELECT * FROM {table}"):
            assert not any(isinstance(v, str) and "Jane Doe" in v for v in row)
    conn.close()


# --- Results page -----------------------------------------------------------


@pytest.fixture
def results_html(client):
    response = client.post("/results", data=results_form())
    assert response.status_code == 200
    return response.get_data(as_text=True)


def test_results_show_scores_out_of_100(results_html):
    assert len(re.findall(r">\d{1,3}/100<", results_html)) == len(JOBS)


def test_results_sorted_highest_first(results_html):
    scores = [int(s) for s in re.findall(r">(\d{1,3})/100<", results_html)]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[-1]


def test_results_best_match_comes_first(results_html):
    assert results_html.index("Backend Intern") < results_html.index("iOS Intern")


def test_results_say_where_job_was_found(results_html):
    for source in ["Greenhouse", "Lever", "Ashby"]:
        assert f"Found on {source}" in results_html


def test_results_apply_links(results_html):
    for n in [1, 2, 3]:
        assert (f'<a href="https://example.com/apply/{n}" target="_blank" rel="noopener">Apply</a>'
                in results_html)


def test_results_show_matched_and_missing_skills(results_html):
    lines = [" ".join(line.split()) for line in
             re.findall(r'<p class="details">(.*?)</p>', results_html, re.S)]
    data_line = next(line for line in lines if "kubernetes" in line)  # the Data Intern row
    assert data_line.startswith("Matched: python · Missing: ")
    assert "kubernetes" in data_line.split("Missing:")[1]


def test_results_show_unknown_requirement_labels(results_html):
    assert "grad date not stated" in results_html


def test_results_message_when_filters_exclude_everything(client):
    form = results_form(locations="Tokyo", remote_ok="")
    form.pop("remote_ok")
    html = client.post("/results", data=form).get_data(as_text=True)
    assert "No matches" in html
    assert "/100" not in html


def test_results_skip_closed_jobs(client, db_path):
    insert_jobs(db_path, [make_job("greenhouse:acme:9", "Closed Intern", "Python.", is_open=0)])
    html = client.post("/results", data=results_form()).get_data(as_text=True)
    assert "Closed Intern" not in html


# --- Escaping ---------------------------------------------------------------


def test_job_title_html_is_escaped(client, db_path):
    insert_jobs(db_path, [make_job("greenhouse:acme:7", "<script>alert(1)</script> Intern",
                                   "Python and SQL.")])
    html = client.post("/results", data=results_form()).get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


# --- Work authorization fallback --------------------------------------------

NO_SPONSOR_JOB = make_job("greenhouse:acme:8", "Sponsor-less Intern",
                          "Python and SQL. We are unable to sponsor visas.")


@pytest.mark.parametrize("work_auth", [None, "", "martian"])
def test_missing_or_unknown_work_auth_is_treated_as_other(client, db_path, work_auth):
    # "Other" never excludes the no-sponsorship job; it labels it instead.
    insert_jobs(db_path, [NO_SPONSOR_JOB])
    form = results_form(work_auth=work_auth)
    if work_auth is None:
        form.pop("work_auth")
    response = client.post("/results", data=form)
    assert response.status_code == 200
    assert "Sponsor-less Intern" in response.get_data(as_text=True)


def test_needs_sponsorship_excludes_no_sponsor_job(client, db_path):
    insert_jobs(db_path, [NO_SPONSOR_JOB])
    html = client.post("/results", data=results_form(work_auth="needs_sponsorship")).get_data(
        as_text=True)
    assert "Sponsor-less Intern" not in html


def test_same_posting_in_two_cities_is_one_row(client, db_path):
    insert_jobs(db_path, [make_job("greenhouse:acme:5", "Backend Intern",
                                   "Build REST APIs in Python and SQL. Graduating in 2027.",
                                   location="Boston, MA")])
    html = client.post("/results", data=results_form()).get_data(as_text=True)
    assert html.count("Backend Intern") == 1
    assert "New York, NY; Boston, MA" in html or "Boston, MA; New York, NY" in html


# --- Degree and interview chance --------------------------------------------
# Synthetic PhD posting, written for these tests.

PHD_JOB = make_job("greenhouse:acme:6", "PhD Intern, Backend", "Build REST APIs in Python and SQL.")


def test_review_prefills_degree_from_resume(review_html):
    assert '<select name="degree">' in review_html
    assert '<option value="bachelors" selected>' in review_html  # "B.S." in RESUME_TEXT


def test_review_offers_rank_by_choice(review_html):
    assert '<select name="sort_by">' in review_html
    assert '<option value="match">' in review_html
    assert '<option value="interview">' in review_html


DISCLAIMER = "not a probability"


def test_interview_sort_shows_disclaimer_and_missing_required(client):
    html = client.post("/results", data=results_form(sort_by="interview")).get_data(as_text=True)
    assert DISCLAIMER in html
    assert "Missing required:" in html


@pytest.mark.parametrize("sort_by", [None, "", "random", "INTERVIEW"])
def test_missing_or_tampered_sort_by_means_match(client, sort_by):
    form = results_form(sort_by=sort_by)
    if sort_by is None:
        form.pop("sort_by")
    html = client.post("/results", data=form).get_data(as_text=True)
    assert DISCLAIMER not in html
    assert "Missing required:" not in html
    assert "Missing:" in html


def test_bachelors_degree_excludes_phd_job(client, db_path):
    insert_jobs(db_path, [PHD_JOB])
    html = client.post("/results", data=results_form(degree="bachelors")).get_data(as_text=True)
    assert "PhD Intern, Backend" not in html


@pytest.mark.parametrize("degree", ["", "doctor-of-everything"])
def test_blank_or_tampered_degree_is_unknown(client, db_path, degree):
    insert_jobs(db_path, [PHD_JOB])
    html = client.post("/results", data=results_form(degree=degree)).get_data(as_text=True)
    assert "PhD Intern, Backend" in html
    assert "degree level not checked" in html


# --- New-posting label ------------------------------------------------------
# Synthetic postings with dates relative to the real clock, since the app uses "now".

from datetime import datetime, timedelta, timezone  # noqa: E402


def posted(days_ago):
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()


NEW_POSTING = dict(make_job("greenhouse:acme:4", "Brand New Intern", "Python and SQL APIs."),
                   posted_at=posted(1))
OLD_POSTING = dict(make_job("lever:acme:5", "Long Open Intern", "Python and SQL APIs.",
                            source="lever"), posted_at=posted(30))


def details_line(html, title):
    """The grey details line of the result row whose title is `title`."""
    row = next(li for li in re.findall(r"<li>(.*?)</li>", html, re.S) if title in li)
    return " ".join(re.search(r'<p class="details">(.*?)</p>', row, re.S).group(1).split())


@pytest.mark.parametrize("sort_by", ["match", "interview"])
def test_new_posting_label_only_on_new_jobs(client, db_path, sort_by):
    insert_jobs(db_path, [NEW_POSTING, OLD_POSTING])
    html = client.post("/results", data=results_form(sort_by=sort_by)).get_data(as_text=True)
    assert "· new posting" in details_line(html, "Brand New Intern")
    assert "new posting" not in details_line(html, "Long Open Intern")
    assert "new posting" not in details_line(html, "Backend Intern")  # posted_at unknown


# --- "View more" paging -----------------------------------------------------
# 45 synthetic postings with distinct titles (so none are grouped) and varied skill overlap
# (so the scores differ). All pass the default filters.

SKILL_POOL = ["Python", "SQL", "React", "Swift", "Kotlin", "Spark", "Go", "Rust"]
MANY_JOBS = [dict(make_job(f"greenhouse:many:{i}", f"Paging Intern {i:02d}",
                           " and ".join(SKILL_POOL[i % 8:i % 8 + 1 + i % 4]) + " work."),
                  external_id=f"many{i}", apply_url=f"https://example.com/many/{i}")
             for i in range(45)]


def result_rows(html):
    """(is_hidden, main score) for each result row, in page order."""
    rows = re.findall(r"<li( hidden)?>(.*?)</li>", html, re.S)
    return [(bool(hidden), int(re.search(r">(\d{1,3})/100<", body).group(1)))
            for hidden, body in rows]


@pytest.fixture
def many_html(client, db_path):
    def get(sort_by="match"):
        insert_jobs(db_path, MANY_JOBS)
        return client.post("/results", data=results_form(sort_by=sort_by)).get_data(as_text=True)
    return get


TOTAL_MANY = len(JOBS) + len(MANY_JOBS)  # 48


@pytest.mark.parametrize("sort_by", ["match", "interview"])
def test_first_page_visible_rest_hidden(many_html, sort_by):
    rows = result_rows(many_html(sort_by))
    assert len(rows) == TOTAL_MANY
    assert [hidden for hidden, _ in rows] == [False] * app_module.PAGE_SIZE + [True] * (
        TOTAL_MANY - app_module.PAGE_SIZE)


@pytest.mark.parametrize("sort_by", ["match", "interview"])
def test_paged_results_show_count_button_and_script(many_html, sort_by):
    html = many_html(sort_by)
    assert f'Showing <span id="shown">20</span> of {TOTAL_MANY}' in html
    assert '<button type="button" id="more">View more</button>' in html
    assert "<script>" in html and "const pageSize = 20;" in html


@pytest.mark.parametrize("sort_by", ["match", "interview"])
def test_visible_rows_are_the_top_scores(many_html, sort_by):
    scores = [score for _, score in result_rows(many_html(sort_by))]
    assert scores == sorted(scores, reverse=True)
    visible = scores[:app_module.PAGE_SIZE]
    assert all(s <= visible[-1] for s in scores[app_module.PAGE_SIZE:])
    assert len(set(scores)) > 1  # the synthetic jobs really do score differently


@pytest.mark.parametrize("sort_by", ["match", "interview"])
def test_few_results_have_no_hidden_rows_or_button(client, sort_by):
    html = client.post("/results", data=results_form(sort_by=sort_by)).get_data(as_text=True)
    rows = result_rows(html)
    assert len(rows) == len(JOBS) and not any(hidden for hidden, _ in rows)
    assert f'Showing <span id="shown">{len(JOBS)}</span> of {len(JOBS)}' in html
    assert 'id="more"' not in html
    assert "<script>" not in html


def test_exactly_page_size_results_has_no_button(client, monkeypatch):
    monkeypatch.setattr(app_module, "PAGE_SIZE", len(JOBS))
    html = client.post("/results", data=results_form()).get_data(as_text=True)
    assert not any(hidden for hidden, _ in result_rows(html))
    assert 'id="more"' not in html


def test_page_size_comes_from_app_setting(many_html, monkeypatch):
    monkeypatch.setattr(app_module, "PAGE_SIZE", 3)
    html = many_html()
    rows = result_rows(html)
    assert [hidden for hidden, _ in rows] == [False] * 3 + [True] * (TOTAL_MANY - 3)
    assert f'Showing <span id="shown">3</span> of {TOTAL_MANY}' in html
    assert "const pageSize = 3;" in html


# --- Company difficulty -----------------------------------------------------
# Synthetic companies and ratings, patched into the app's config for these tests only.

TEST_SELECTIVITY = {"very_hard": 0.4, "hard": 0.6, "moderate": 0.8, "unlisted": 0.9,
                    "companies": {"Sourced Co": "very_hard", "Rated Co": "hard"},
                    "sources": {"Sourced Co": "https://example.com/sourced-co-figures"}}
COMPANY_JOBS = [
    dict(make_job("greenhouse:sourced:1", "Sourced Intern", "Python and SQL APIs."),
         company="Sourced Co", external_id="s1"),
    dict(make_job("greenhouse:rated:1", "Rated Intern", "Python and SQL APIs."),
         company="Rated Co", external_id="r1"),
]


@pytest.fixture
def company_html(client, db_path, monkeypatch):
    monkeypatch.setitem(app_module.CONFIG, "selectivity", TEST_SELECTIVITY)
    insert_jobs(db_path, COMPANY_JOBS)

    def get(sort_by):
        return client.post("/results", data=results_form(sort_by=sort_by)).get_data(as_text=True)
    return get


def test_interview_mode_shows_sourced_company_difficulty(company_html):
    line = details_line(company_html("interview"), "Sourced Intern")
    assert "company difficulty: very hard (sourced)" in line


def test_interview_mode_shows_your_rating_for_unsourced_company(company_html):
    line = details_line(company_html("interview"), "Rated Intern")
    assert "company difficulty: hard (your rating)" in line


def test_interview_mode_shows_nothing_for_unlisted_company(company_html):
    assert "company difficulty" not in details_line(company_html("interview"), "Backend Intern")


def test_match_mode_shows_no_company_difficulty(company_html):
    assert "company difficulty" not in company_html("match")


def test_interview_disclaimer_mentions_company_difficulty(client):
    html = client.post("/results", data=results_form(sort_by="interview")).get_data(as_text=True)
    disclaimer = next(p for p in re.findall(r'<p class="muted">(.*?)</p>', html, re.S)
                      if "Interview chance" in p)
    assert "company difficulty" in disclaimer and "not a probability" in disclaimer


# --- What a company rating is based on: sourced, pay basis, or your rating --------------
# Synthetic companies and pay figures, patched into the app's config for these tests only.

BASIS_SELECTIVITY = dict(
    TEST_SELECTIVITY,
    companies={"Sourced Co": "very_hard", "Rated Co": "hard", "Paid Co": "hard"},
    # Sourced Co has a basis too: the published figure must win.
    basis={"Sourced Co": "intern pay ~$70/hr, 2 data points",
           "Paid Co": "intern pay ~$48/hr, 3 data points"})
PAID_JOB = dict(make_job("greenhouse:paid:1", "Paid Intern", "Python and SQL APIs."),
                company="Paid Co", external_id="p1")


@pytest.fixture
def basis_html(client, db_path, monkeypatch):
    monkeypatch.setitem(app_module.CONFIG, "selectivity", BASIS_SELECTIVITY)
    insert_jobs(db_path, [*COMPANY_JOBS, PAID_JOB])

    def get(sort_by):
        return client.post("/results", data=results_form(sort_by=sort_by)).get_data(as_text=True)
    return get


def test_sourced_label_wins_over_basis(basis_html):
    line = details_line(basis_html("interview"), "Sourced Intern")
    assert "company difficulty: very hard (sourced)" in line
    assert "intern pay" not in line


def test_basis_only_company_shows_pay_basis(basis_html):
    line = details_line(basis_html("interview"), "Paid Intern")
    assert "company difficulty: hard (intern pay ~$48/hr, 3 data points)" in line


def test_rated_company_without_basis_shows_your_rating(basis_html):
    line = details_line(basis_html("interview"), "Rated Intern")
    assert "company difficulty: hard (your rating)" in line


def test_unrated_company_shows_no_basis(basis_html):
    assert "company difficulty" not in details_line(basis_html("interview"), "Backend Intern")


def test_match_mode_shows_no_basis(basis_html):
    html = basis_html("match")
    assert "company difficulty" not in html and "intern pay" not in html


# --- Title-only jobs, the SpeedyApply marker and the newer board names --------

def row_text(html, title):
    """The text of the result row whose title is `title`, whitespace collapsed."""
    row = next(li for li in re.findall(r"<li>(.*?)</li>", html, re.S) if title in li)
    return " ".join(re.sub(r"<[^>]+>", " ", row).split())


def test_title_only_and_list_markers(client, db_path):
    insert_jobs(db_path, [
        dict(make_job("speedyapply:list:abc", "Listed Only Intern", "", source="speedyapply"),
             title_only=1, on_list=1),
        dict(make_job("greenhouse:acme:5", "On List Intern", "Python and SQL."), on_list=1)])
    html = client.post("/results", data=results_form()).get_data(as_text=True)
    assert "Found on the SpeedyApply list (title only)" in row_text(html, "Listed Only Intern")
    assert "Found on Greenhouse · Listed on SpeedyApply" in row_text(html, "On List Intern")
    assert "Listed on SpeedyApply" not in row_text(html, "Backend Intern")


def test_new_board_source_names(client, db_path):
    insert_jobs(db_path, [
        make_job("smartrecruiters:acme:6", "SR Intern", "Python.", source="smartrecruiters"),
        make_job("workable:acme:7", "Workable Intern", "SQL.", source="workable"),
        make_job("lever_eu:acme:8", "EU Intern", "React.", source="lever_eu")])
    html = client.post("/results", data=results_form()).get_data(as_text=True)
    assert "Found on SmartRecruiters" in row_text(html, "SR Intern")
    assert "Found on Workable" in row_text(html, "Workable Intern")
    assert "Found on Lever" in row_text(html, "EU Intern")
