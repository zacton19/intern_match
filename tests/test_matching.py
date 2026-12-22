"""Filtering and ranking tests. Every job and resume here is synthetic (written for these
tests), and the sentence-transformers model is replaced by a tiny fake encoder, so the
tests need no network access and no model download."""

import hashlib

import numpy as np
import pytest

import db
import matching
from matching import (
    check_graduation,
    check_location,
    check_work_auth,
    clamp01,
    grad_year_range,
    skills_component,
    tokenize,
)
from resume_parser import load_skills

CONFIG = {
    "ranking": {"bm25": 0.3, "embedding": 0.4, "skills": 0.3},
    "calibration": {"bm25_full": 0.15, "cosine_low": 0.20, "cosine_high": 0.70},
    "interview": {"company": 0.35, "required_skills": 0.25, "degree": 0.15,
                  "grad_fit": 0.10, "freshness": 0.10, "openings": 0.05,
                  "degree_preferred_penalty": 0.6,
                  "grad_unstated": 0.85, "fresh_days": 14, "stale_days": 90,
                  "stale_floor": 0.7, "freshness_unknown": 0.85, "openings_single": 0.9,
                  "openings_full": 4, "new_posting_days": 3, "new_posting_boost": 1.10},
    # Synthetic ratings for the tests; "Acme" (every make_job company) stays unlisted.
    "selectivity": {"very_hard": 0.4, "hard": 0.6, "moderate": 0.8, "unlisted": 0.9,
                    "companies": {"Big Co": "very_hard", "Mid Co.": "moderate"},
                    "sources": {"Big Co": "https://example.com/big-co-figures"}},
}


def make_job(title="Software Engineering Intern", description="", location="New York, NY",
             remote=False, job_id="greenhouse:acme:1"):
    """A job dict with the same keys as a row of the `jobs` table."""
    return {"id": job_id, "source": "greenhouse", "company": "Acme",
            "external_id": job_id.split(":")[-1], "title": title, "location": location,
            "remote": int(remote), "description": description,
            "apply_url": f"https://example.com/{job_id}", "posted_at": None,
            "first_seen": "2026-12-01", "last_seen": "2026-12-01", "is_open": 1}


@pytest.fixture(scope="module")
def skills():
    return load_skills()


# --- Work authorization -----------------------------------------------------

CLEARANCE_JOB = make_job(description="An active US Security clearance is required.")


def test_clearance_required_excludes_permanent_resident():
    assert check_work_auth(CLEARANCE_JOB, "permanent_resident") == ("exclude", None)


def test_clearance_required_excludes_needs_sponsorship():
    assert check_work_auth(CLEARANCE_JOB, "needs_sponsorship") == ("exclude", None)


def test_clearance_required_keeps_citizen():
    assert check_work_auth(CLEARANCE_JOB, "citizen") == ("keep", None)


@pytest.mark.parametrize("wording", ["is preferred", "is a plus"])
def test_optional_clearance_only_labels(wording):
    job = make_job(description=f"A US Security clearance {wording}.")
    assert check_work_auth(job, "permanent_resident") == (
        "keep", "security clearance may be required")


US_PERSON_JOB = make_job(description="U.S. Person Required. Build satellites.")


def test_us_person_excludes_needs_sponsorship():
    assert check_work_auth(US_PERSON_JOB, "needs_sponsorship") == ("exclude", None)


def test_us_person_keeps_permanent_resident():
    assert check_work_auth(US_PERSON_JOB, "permanent_resident") == ("keep", None)


NO_SPONSOR_JOB = make_job(description="Candidates are not eligible for immigration sponsorship.")


def test_no_sponsorship_excludes_needs_sponsorship():
    assert check_work_auth(NO_SPONSOR_JOB, "needs_sponsorship") == ("exclude", None)


@pytest.mark.parametrize("work_auth", ["citizen", "permanent_resident"])
def test_no_sponsorship_keeps_others(work_auth):
    assert check_work_auth(NO_SPONSOR_JOB, work_auth) == ("keep", None)


def test_unstated_work_auth_labelled_for_needs_sponsorship():
    job = make_job(description="Write Python services.")
    assert check_work_auth(job, "needs_sponsorship") == ("keep", "work authorization not stated")


@pytest.mark.parametrize("job", [CLEARANCE_JOB, US_PERSON_JOB, NO_SPONSOR_JOB])
def test_other_never_excludes(job):
    decision, label = check_work_auth(job, "other")
    assert decision == "keep"
    assert label


# --- Graduation -------------------------------------------------------------


@pytest.mark.parametrize("title, description, expected", [
    ("Software Engineer Intern (Grad Year: Spring 2028)", "", (2028, 2028)),
    ("Intern", "Must be graduating between December 2027 and June 2028.", (2027, 2028)),
    ("Intern", "Open to students graduating in 2027 or later.", (2027, 9999)),
    ("Intern", "You must be graduating by June 2028.", (0, 2028)),
    ("Intern", "Graduating in 2027 or later. Ideally your final internship before graduation.",
     (2027, 9999)),
    ("Intern", "Open to undergraduate students for summer 2027.", None),
])
def test_grad_year_range(title, description, expected):
    assert grad_year_range(make_job(title=title, description=description)) == expected


GRAD_2028_JOB = make_job(title="Software Engineer Intern (Grad Year: Spring 2028)")


def test_grad_year_outside_range_excluded():
    assert check_graduation(GRAD_2028_JOB, 2026) == ("exclude", None)


def test_grad_year_inside_range_kept():
    assert check_graduation(GRAD_2028_JOB, 2028) == ("keep", None)


def test_job_without_grad_range_labelled():
    assert check_graduation(make_job(description="Write code."), 2027) == (
        "keep", "grad date not stated")


def test_unknown_user_grad_year_kept():
    assert check_graduation(GRAD_2028_JOB, None) == ("keep", None)


# --- Location ---------------------------------------------------------------


def test_location_substring_match_is_case_insensitive():
    job = make_job(location="New York, NY (HQ)")
    assert check_location(job, ["new york"], remote_ok=False) == ("keep", None)


def test_location_mismatch_excluded():
    job = make_job(location="Seattle, WA")
    assert check_location(job, ["New York"], remote_ok=False) == ("exclude", None)


def test_remote_job_kept_when_remote_ok():
    job = make_job(location="Remote - US", remote=True)
    assert check_location(job, ["Boston"], remote_ok=True) == ("keep", None)


def test_remote_job_excluded_when_remote_not_ok():
    job = make_job(location="Remote - US", remote=True)
    assert check_location(job, ["Boston"], remote_ok=False) == ("exclude", None)


def test_vague_location_kept_and_labelled():
    job = make_job(location="In-Office")
    assert check_location(job, ["Boston"], remote_ok=False) == ("keep", "location unclear")


def test_no_places_means_no_location_filter():
    job = make_job(location="Tokyo, Japan")
    assert check_location(job, [], remote_ok=False) == ("keep", None)


# --- Small helpers ----------------------------------------------------------


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("Build APIs with the Python team") == ["build", "apis", "python", "team"]


def test_tokenize_keeps_programming_language_names():
    assert tokenize("C++, C#, Node.js and .NET") == ["c++", "c#", "node.js", ".net"]


@pytest.mark.parametrize("x, expected", [(-0.5, 0.0), (0.3, 0.3), (1.7, 1.0)])
def test_clamp01(x, expected):
    assert clamp01(x) == expected


def test_skills_component_share_matched_missing():
    share, matched, missing = skills_component(["Python", "sql"], ["kubernetes", "python", "sql"])
    assert share == pytest.approx(2 / 3)
    assert matched == ["python", "sql"]
    assert missing == ["kubernetes"]


def test_skills_component_none_when_job_has_no_skills():
    assert skills_component(["python"], []) == (None, [], [])


# --- Fake embedding model ---------------------------------------------------


class FakeModel:
    """Stands in for SentenceTransformer: a bag-of-words vector over 64 hashed buckets.

    Texts that share words get a high cosine, unrelated texts a low one, and the vectors
    are deterministic (sha256, not Python's randomised hash()). `encoded` counts texts.
    """

    def __init__(self):
        self.encoded = 0

    def _vector(self, text):
        vector = np.zeros(64, dtype=np.float32)
        for token in tokenize(text):
            vector[hashlib.sha256(token.encode()).digest()[0] % 64] += 1
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            self.encoded += 1
            return self._vector(texts)
        self.encoded += len(texts)
        return np.array([self._vector(t) for t in texts])


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(matching, "get_model", lambda: model)
    return model


@pytest.fixture
def conn(tmp_path):
    connection = db.connect(tmp_path / "jobs.db")
    yield connection
    connection.close()


def insert_jobs(conn, jobs):
    for job in jobs:
        conn.execute(f"INSERT INTO jobs ({', '.join(job)}) VALUES ({', '.join('?' * len(job))})",
                     list(job.values()))
    conn.commit()


# --- Embedding cache --------------------------------------------------------


def test_second_call_uses_cached_embeddings(fake_model, conn):
    jobs = [make_job(job_id="greenhouse:acme:1", description="Python backend"),
            make_job(job_id="greenhouse:acme:2", description="React frontend")]
    first = matching.job_embeddings(jobs, conn)
    assert fake_model.encoded == 2

    second = matching.job_embeddings(jobs, conn)
    assert fake_model.encoded == 2  # nothing re-encoded
    assert all(np.allclose(a, b) for a, b in zip(first, second))


def test_changed_description_reencodes_only_that_job(fake_model, conn):
    jobs = [make_job(job_id="greenhouse:acme:1", description="Python backend"),
            make_job(job_id="greenhouse:acme:2", description="React frontend")]
    matching.job_embeddings(jobs, conn)

    jobs[1] = make_job(job_id="greenhouse:acme:2", description="Kotlin Android apps")
    matching.job_embeddings(jobs, conn)
    assert fake_model.encoded == 3


# --- Scoring and ranking end to end -----------------------------------------

RESUME = {
    "text": "Computer science student. Built REST APIs in Python with PostgreSQL and Docker.",
    "skills": ["docker", "postgresql", "python"],
    "grad_year": 2027, "grad_month": 5,
    "experience": "Backend intern: Python, PostgreSQL, Docker, REST APIs.",
    "projects": "Python web scraper with a PostgreSQL database.",
}

MATCHING_JOB = make_job(
    job_id="greenhouse:acme:1", title="Backend Software Engineering Intern",
    description="Build REST APIs in Python. Store data in PostgreSQL. Deploy with Docker.")
UNRELATED_JOB = make_job(
    job_id="lever:bakery:2", title="Pastry Intern",
    description="Bake croissants and decorate cakes in our kitchen. Knead dough daily.")
FILLER_JOBS = [make_job(job_id=f"ashby:co:{i}", title=f"Marketing Intern {i}",
                        description="Plan social media campaigns and write newsletters.")
               for i in range(3)]


def test_scores_are_ints_from_0_to_100(fake_model, conn, skills):
    results = matching.score_jobs(RESUME, [MATCHING_JOB, UNRELATED_JOB], conn, CONFIG, skills)
    for result in results:
        assert isinstance(result["score"], int)
        assert 0 <= result["score"] <= 100


def test_skill_none_renormalises_other_weights(fake_model, conn, skills):
    [result] = matching.score_jobs(RESUME, [UNRELATED_JOB], conn, CONFIG, skills)
    assert result["skill"] is None
    expected = (0.3 * result["bm25"] + 0.4 * result["embedding"]) / 0.7
    assert result["score"] == round(100 * expected)


def test_matched_and_missing_skills(fake_model, conn, skills):
    job = make_job(description="We use Python, Docker and Kubernetes.")
    [result] = matching.score_jobs(RESUME, [job], conn, CONFIG, skills)
    assert result["matched_skills"] == ["docker", "python"]
    assert result["missing_skills"] == ["kubernetes"]
    assert result["skill"] == pytest.approx(2 / 3)


def test_rank_sorts_highest_first_and_matching_job_wins(fake_model, conn, skills):
    insert_jobs(conn, [UNRELATED_JOB, MATCHING_JOB, *FILLER_JOBS])
    results = matching.rank(RESUME, {}, conn, CONFIG, skills)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0]["job"]["id"] == MATCHING_JOB["id"]
    assert results[0]["score"] > results[-1]["score"]


def test_rank_respects_top_n(fake_model, conn, skills):
    insert_jobs(conn, [UNRELATED_JOB, MATCHING_JOB, *FILLER_JOBS])
    assert len(matching.rank(RESUME, {}, conn, CONFIG, skills, top_n=2)) == 2


@pytest.mark.parametrize("method", ["bm25", "embedding"])
def test_rank_by_single_component(fake_model, conn, skills, method):
    insert_jobs(conn, [UNRELATED_JOB, MATCHING_JOB, *FILLER_JOBS])
    results = matching.rank(RESUME, {}, conn, CONFIG, skills, method=method)
    values = [r[method] for r in results]
    assert values == sorted(values, reverse=True)


def test_rank_skips_closed_jobs(fake_model, conn, skills):
    closed = dict(MATCHING_JOB, is_open=0)
    insert_jobs(conn, [closed, UNRELATED_JOB])
    ids = [r["job"]["id"] for r in matching.rank(RESUME, {}, conn, CONFIG, skills)]
    assert ids == [UNRELATED_JOB["id"]]


def test_rank_applies_filters_and_attaches_labels(fake_model, conn, skills):
    wrong_year = make_job(job_id="greenhouse:acme:3", title="Intern (Grad Year: Spring 2029)",
                          description="Python APIs.")
    far_away = make_job(job_id="greenhouse:acme:4", location="Tokyo, Japan",
                        description="Python APIs.")
    insert_jobs(conn, [MATCHING_JOB, wrong_year, far_away])
    prefs = {"work_auth": "needs_sponsorship", "locations": ["New York"], "remote_ok": False}

    results = matching.rank(RESUME, prefs, conn, CONFIG, skills)
    assert [r["job"]["id"] for r in results] == [MATCHING_JOB["id"]]
    assert results[0]["labels"] == ["work authorization not stated", "grad date not stated"]


# --- Same posting in several cities -----------------------------------------


def result_for(job, score):
    return {"job": job, "score": score}


def test_group_duplicates_keeps_best_score_and_merges_locations():
    warsaw = make_job(job_id="greenhouse:acme:5", location="Warsaw")
    vancouver = make_job(job_id="greenhouse:acme:6", location="Vancouver")
    [result] = matching.group_duplicates([result_for(warsaw, 80), result_for(vancouver, 60)])
    assert result["score"] == 80
    assert result["job"]["id"] == warsaw["id"]
    assert result["locations"] == "Warsaw; Vancouver"


def test_group_duplicates_leaves_job_dict_untouched():
    job = make_job(location="Warsaw")
    matching.group_duplicates([result_for(job, 80)])
    assert job["location"] == "Warsaw" and "locations" not in job


def test_group_duplicates_skips_empty_and_repeated_locations():
    jobs = [make_job(job_id=f"greenhouse:acme:{i}", location=loc)
            for i, loc in enumerate(["Warsaw", "", "Warsaw", "Oslo"])]
    [result] = matching.group_duplicates([result_for(job, 50) for job in jobs])
    assert result["locations"] == "Warsaw; Oslo"


def test_group_duplicates_keeps_different_titles_apart_in_order():
    a = make_job(job_id="greenhouse:acme:1", title="Backend Intern")
    b = make_job(job_id="greenhouse:acme:2", title="Frontend Intern")
    grouped = matching.group_duplicates([result_for(a, 90), result_for(b, 40)])
    assert [r["job"]["title"] for r in grouped] == ["Backend Intern", "Frontend Intern"]


def test_rank_top_n_counts_groups_not_rows(fake_model, conn, skills):
    copies = [dict(MATCHING_JOB, id=f"greenhouse:acme:{10 + i}", location=city)
              for i, city in enumerate(["Reykjavik", "Vancouver", "Warsaw"])]
    insert_jobs(conn, [*copies, UNRELATED_JOB])
    results = matching.rank(RESUME, {}, conn, CONFIG, skills, top_n=2)
    assert [r["job"]["title"] for r in results] == [MATCHING_JOB["title"], UNRELATED_JOB["title"]]
    assert set(results[0]["locations"].split("; ")) == {"Reykjavik", "Vancouver", "Warsaw"}


def test_score_does_not_depend_on_location_filter(fake_model, conn, skills):
    # A partial match: one shared word ("python"), so its BM25 ratio is not clamped to 1.
    partial = make_job(job_id="greenhouse:acme:6", title="Marketing Intern",
                       description="Plan social media campaigns, write newsletters and track "
                                   "results in Python notebooks for our growth team.")
    far_away = make_job(job_id="greenhouse:acme:5", location="Tokyo, Japan",
                        description="Python notebooks for the growth team in Tokyo.")
    insert_jobs(conn, [partial, far_away, UNRELATED_JOB, *FILLER_JOBS])

    def partial_result(prefs):
        results = matching.rank(RESUME, prefs, conn, CONFIG, skills)
        return next(r for r in results if r["job"]["id"] == partial["id"])

    everywhere = partial_result({})
    new_york_only = partial_result({"locations": ["New York"], "remote_ok": False})
    # The Tokyo job is filtered out of the second search, but BM25 still counts it when
    # working out how rare "python" is, so the partial match scores exactly the same.
    assert new_york_only["bm25"] == everywhere["bm25"]
    assert new_york_only["score"] == everywhere["score"]


# --- Interview chance index -------------------------------------------------
# Synthetic postings, written for these tests. `now` is always passed in, so nothing
# depends on today's date.

from datetime import datetime, timedelta, timezone  # noqa: E402

from matching import (  # noqa: E402
    check_degree,
    degree_signal,
    freshness_signal,
    grad_fit_signal,
    job_degree_level,
    openings_signal,
    required_skills_signal,
    required_text,
)

INTERVIEW = CONFIG["interview"]
NOW = datetime(2026, 12, 22, tzinfo=timezone.utc)


def days_ago(days):
    return (NOW - timedelta(days=days)).isoformat()


# Job degree level

@pytest.mark.parametrize("title, description, expected", [
    ("PhD Intern, Data Science", "", ("phd", "clear")),
    ("Master's Machine Learning Engineer, Intern", "", ("masters", "clear")),
    ("Research Intern", "You are currently pursuing a Ph.D. in CS.", ("phd", "clear")),
    ("Research Intern", "Working towards a Master's or PhD in CS.", ("masters", "clear")),
    ("PhD Intern", "Currently pursuing a Bachelor's, Master's or PhD.", None),
    ("Research Intern", "Graduate degrees are preferred, but not a must.",
     ("masters", "preferred")),
    ("Software Engineering Intern", "Write Python services with our team.", None),
])
def test_job_degree_level(title, description, expected):
    assert job_degree_level(make_job(title=title, description=description)) == expected


# check_degree

PHD_JOB = make_job(title="PhD Intern, Data Science")
MASTERS_JOB = make_job(title="Master's Machine Learning Engineer, Intern")
PREFERS_GRAD_JOB = make_job(description="Graduate degrees are preferred.")


def test_bachelors_excluded_from_phd_job():
    assert check_degree(PHD_JOB, "bachelors") == ("exclude", None)


def test_masters_kept_for_masters_job():
    assert check_degree(MASTERS_JOB, "masters") == ("keep", None)


@pytest.mark.parametrize("job", [PHD_JOB, MASTERS_JOB, PREFERS_GRAD_JOB, make_job()])
def test_phd_student_keeps_everything(job):
    assert check_degree(job, "phd") == ("keep", None)


def test_unknown_degree_keeps_and_labels_degree_specific_job():
    assert check_degree(PHD_JOB, None) == ("keep", "degree level not checked")


def test_preferred_higher_degree_never_excludes():
    assert check_degree(PREFERS_GRAD_JOB, "bachelors") == ("keep", None)


def test_filter_jobs_drops_phd_job_for_bachelors():
    kept = matching.filter_jobs([PHD_JOB], {"degree": "bachelors"}, {})
    assert kept == []


# required_text

@pytest.mark.parametrize("heading", ["Preferred qualifications", "Nice to haves:",
                                     "Bonus points"])
def test_required_text_stops_at_preferred_heading(heading):
    job = make_job(description=f"You know Java.\n{heading}\nYou know Kubernetes.")
    text = required_text(job)
    assert "Java" in text and "Kubernetes" not in text


def test_required_text_ignores_inline_preferred():
    job = make_job(description="You know Java, Python preferred.\nYou know SQL.")
    assert "SQL" in required_text(job)


def test_required_text_ignores_short_preferred_bullet():
    # A requirement bullet like "- Python experience preferred" is not a section heading.
    job = make_job(description="Requirements:\n- Python experience preferred\n- You know SQL")
    assert "SQL" in required_text(job)


def test_required_text_without_heading_is_whole_text():
    job = make_job(description="You know Java and Kubernetes.")
    assert required_text(job) == matching.job_text(job)


# Signals

def test_degree_signal_fine_is_one():
    assert degree_signal(make_job(), "bachelors", INTERVIEW) == 1.0


def test_degree_signal_preferred_higher_degree_is_penalised():
    assert degree_signal(PREFERS_GRAD_JOB, "bachelors", INTERVIEW) == 0.6


def test_degree_signal_unknown_degree_not_penalised():
    assert degree_signal(PREFERS_GRAD_JOB, None, INTERVIEW) == 1.0


def test_grad_fit_in_range_is_one():
    job = make_job(title="Intern (Grad Year: Spring 2028)")
    assert grad_fit_signal(job, 2028, INTERVIEW) == 1.0


def test_grad_fit_unstated_uses_config():
    assert grad_fit_signal(make_job(), 2028, INTERVIEW) == 0.85


def test_required_skills_counts_missing(skills):
    job = make_job(description="You know Python, Docker and Kubernetes.")
    share, missing = required_skills_signal(job, ["python", "docker"], skills)
    assert share == pytest.approx(2 / 3)
    assert missing == ["kubernetes"]


def test_required_skills_ignores_preferred_section(skills):
    job = make_job(description="You know Python.\nNice to haves:\nKubernetes")
    assert required_skills_signal(job, ["python"], skills) == (1.0, [])


def test_required_skills_no_known_skills_is_one(skills):
    job = make_job(description="Bake croissants in our kitchen.")
    assert required_skills_signal(job, [], skills) == (1.0, [])


@pytest.mark.parametrize("days, expected", [(0, 1.0), (14, 1.0), (52, 0.85), (90, 0.7),
                                            (400, 0.7)])
def test_freshness_by_age(days, expected):
    assert freshness_signal(days_ago(days), INTERVIEW, NOW) == pytest.approx(expected)


@pytest.mark.parametrize("posted_at", [None, "", "last Tuesday"])
def test_freshness_unknown_date(posted_at):
    assert freshness_signal(posted_at, INTERVIEW, NOW) == 0.85


@pytest.mark.parametrize("posted_at", ["2026-12-20T10:00:00Z", "2026-12-20T10:00:00+05:00",
                                       "2026-12-20T10:00:00-08:00", "2026-12-20"])
def test_freshness_reads_timezone_formats(posted_at):
    assert freshness_signal(posted_at, INTERVIEW, NOW) == 1.0


@pytest.mark.parametrize("openings, expected", [(1, 0.9), (2, 0.9 + 0.1 / 3),
                                                (3, 0.9 + 0.2 / 3), (4, 1.0), (9, 1.0)])
def test_openings_signal(openings, expected):
    assert openings_signal(openings, INTERVIEW) == pytest.approx(expected)


def test_group_duplicates_counts_openings_across_merged_rows():
    a = make_job(job_id="greenhouse:acme:1", location="Seattle; Austin")
    b = make_job(job_id="greenhouse:acme:2", location="Austin; Denver")
    [result] = matching.group_duplicates([result_for(a, 70), result_for(b, 60)])
    assert result["openings"] == 3


# accessibility

def test_accessibility_perfect_posting_at_unlisted_company(skills):
    # Every posting signal is 1.0; only the company signal (unlisted, 0.9) is below 1.
    job = dict(make_job(title="Intern (Grad Year: Spring 2028)", description="Python."),
               posted_at=days_ago(1))
    result = {"job": job, "openings": 4}
    resume = {"skills": ["python"], "grad_year": 2028, "degree": "bachelors"}
    access, missing = matching.accessibility(result, resume, CONFIG, skills, NOW)
    assert access == pytest.approx(0.35 * 0.9 + 0.65)
    assert missing == []


def test_accessibility_is_weighted_average(skills):
    job = dict(make_job(description="Python and Kubernetes. Graduate degrees are preferred."),
               posted_at=None)
    result = {"job": job, "openings": 1}
    resume = {"skills": ["python"], "grad_year": 2027, "degree": "bachelors"}
    access, missing = matching.accessibility(result, resume, CONFIG, skills, NOW)
    expected = 0.35 * 0.9 + 0.15 * 0.6 + 0.10 * 0.85 + 0.25 * 0.5 + 0.10 * 0.85 + 0.05 * 0.9
    assert access == pytest.approx(expected)
    assert 0.0 <= access <= 1.0
    assert missing == ["kubernetes"]


# Company difficulty (synthetic ratings from CONFIG["selectivity"])

@pytest.mark.parametrize("company, expected", [
    ("Big Co", (0.4, "very_hard", True)),
    ("big co", (0.4, "very_hard", True)),       # case is ignored
    ("BigCo", (0.4, "very_hard", True)),        # so are spaces...
    ("Mid Co", (0.8, "moderate", False)),       # ...and punctuation; not in sources
    ("Acme", (0.9, None, False)),               # unlisted
    (None, (0.9, None, False)),
])
def test_company_signal(company, expected):
    assert matching.company_signal(company, CONFIG) == expected


def test_unlisted_is_easier_than_every_tier():
    tiers = CONFIG["selectivity"]
    assert all(tiers["unlisted"] > tiers[t] for t in matching.COMPANY_TIERS)


def test_unknown_tier_in_config_raises():
    typo = dict(CONFIG, selectivity=dict(CONFIG["selectivity"], companies={"Big Co": "very hard"}))
    with pytest.raises(ValueError, match="very hard"):
        matching.company_signal("Acme", typo)  # fails even for a company that isn't listed


def test_hard_company_lowers_accessibility(skills):
    resume = {"skills": ["python"], "grad_year": 2028, "degree": "bachelors"}
    job = dict(make_job(description="Python."), posted_at=days_ago(1))
    unlisted, _ = matching.accessibility({"job": job}, resume, CONFIG, skills, NOW)
    hard, _ = matching.accessibility({"job": dict(job, company="Big Co")}, resume, CONFIG,
                                     skills, NOW)
    assert hard == pytest.approx(unlisted - 0.35 * (0.9 - 0.4))


# rank(sort_by="interview")

# Best match on paper, but Kubernetes is required (the resume lacks it) and it is stale.
STALE_JOB = dict(make_job(
    job_id="greenhouse:acme:21", title="Backend Software Engineering Intern",
    description="Build APIs in Python. Store data in PostgreSQL. Deploy with Docker "
                "and Kubernetes."), posted_at=days_ago(120))
# Kubernetes is only a nice-to-have here and the posting is new.
FRESH_JOB = dict(make_job(
    job_id="greenhouse:acme:22", title="Platform Engineering Intern",
    description="Build APIs in Python. Store data in PostgreSQL. Deploy with Docker.\n"
                "Nice to haves:\nKubernetes and on-call rotations."), posted_at=days_ago(2))


def interview_rank(conn, skills, **kwargs):
    insert_jobs(conn, [STALE_JOB, FRESH_JOB, UNRELATED_JOB, *FILLER_JOBS])
    return matching.rank(RESUME, {}, conn, CONFIG, skills, now=NOW, **kwargs)


def test_interview_index_is_score_times_accessibility(fake_model, conn, skills):
    for result in interview_rank(conn, skills, sort_by="interview"):
        boost = INTERVIEW["new_posting_boost"] if result["is_new"] else 1.0
        expected = min(100, round(result["score"] * result["accessibility"] * boost))
        assert result["interview_index"] == expected


def test_interview_sort_is_by_index(fake_model, conn, skills):
    indexes = [r["interview_index"] for r in interview_rank(conn, skills, sort_by="interview")]
    assert indexes == sorted(indexes, reverse=True)


# FRESH_JOB posted 7 days ago: still fully fresh (<= fresh_days) but too old for the
# new-posting boost, so the next test checks accessibility on its own.
UNBOOSTED_FRESH_JOB = dict(FRESH_JOB, posted_at=days_ago(7))


# Both jobs are at the same (unlisted) company, so company difficulty can't separate them.
# With company weighing 0.35 the posting signals only move a job a few points, so this test
# switches the company weight off (accessibility divides by the weight sum) to check the
# posting signals on their own.
POSTING_ONLY = dict(CONFIG, interview=dict(INTERVIEW, company=0.0))


def test_stale_job_missing_required_skill_drops_below_fresh_job(fake_model, conn, skills):
    insert_jobs(conn, [STALE_JOB, UNBOOSTED_FRESH_JOB, UNRELATED_JOB, *FILLER_JOBS])
    by_match = matching.rank(RESUME, {}, conn, POSTING_ONLY, skills, sort_by="match", now=NOW)
    stale = next(r for r in by_match if r["job"]["id"] == STALE_JOB["id"])
    fresh = next(r for r in by_match if r["job"]["id"] == UNBOOSTED_FRESH_JOB["id"])
    assert not stale["is_new"] and not fresh["is_new"]  # no boost on either side
    assert stale["score"] > fresh["score"]  # the stale job is the better match...
    assert stale["missing_required"] == ["kubernetes"] and fresh["missing_required"] == []
    assert stale["interview_index"] < fresh["interview_index"]  # ...but the worse bet

    by_interview = matching.rank(RESUME, {}, conn, POSTING_ONLY, skills, sort_by="interview",
                                 now=NOW)
    ids = [r["job"]["id"] for r in by_interview]
    assert ids.index(UNBOOSTED_FRESH_JOB["id"]) < ids.index(STALE_JOB["id"])


def test_match_sort_unchanged_by_interview_index(fake_model, conn, skills):
    results = interview_rank(conn, skills, sort_by="match")
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0]["job"]["id"] == STALE_JOB["id"]


def test_interview_sort_respects_top_n(fake_model, conn, skills):
    assert len(interview_rank(conn, skills, sort_by="interview", top_n=2)) == 2


def test_rank_excludes_phd_job_for_bachelors(fake_model, conn, skills):
    phd = make_job(job_id="greenhouse:acme:23", title="PhD Intern, Backend",
                   description="Build REST APIs in Python.")
    insert_jobs(conn, [phd, MATCHING_JOB])
    resume = dict(RESUME, degree="bachelors")
    ids = [r["job"]["id"] for r in matching.rank(resume, {}, conn, CONFIG, skills,
                                                 sort_by="interview", now=NOW)]
    assert ids == [MATCHING_JOB["id"]]


# --- New-posting boost ------------------------------------------------------
# Synthetic postings, written for these tests. `now` is always passed in.

from matching import is_new_posting, posting_age_days  # noqa: E402

BOOST = INTERVIEW["new_posting_boost"]


def test_posting_age_days_known_age():
    assert posting_age_days(days_ago(5), NOW) == pytest.approx(5.0)
    assert posting_age_days((NOW - timedelta(hours=36)).isoformat(), NOW) == pytest.approx(1.5)


@pytest.mark.parametrize("posted_at", [None, "", "last Tuesday", "2026-13-45"])
def test_posting_age_days_unknown_is_none(posted_at):
    assert posting_age_days(posted_at, NOW) is None


@pytest.mark.parametrize("posted_at, expected", [
    ("2026-12-20T00:00:00Z", 2.0),         # UTC "Z" suffix
    ("2026-12-20T00:00:00+06:00", 2.25),   # 2026-12-19T18:00 UTC
    ("2026-12-20T00:00:00-06:00", 1.75),   # 2026-12-20T06:00 UTC
    ("2026-12-20T00:00:00", 2.0),          # no offset is read as UTC
])
def test_posting_age_days_reads_timezones(posted_at, expected):
    assert posting_age_days(posted_at, NOW) == pytest.approx(expected)


@pytest.mark.parametrize("days, expected", [(0, True), (2.9, True), (3.0, False),
                                            (10, False), (-1, True)])  # -1: future date
def test_is_new_posting_by_age(days, expected):
    assert is_new_posting(days_ago(days), INTERVIEW, NOW) is expected


@pytest.mark.parametrize("posted_at", [None, "", "last Tuesday"])
def test_is_new_posting_unknown_date_is_not_new(posted_at):
    assert is_new_posting(posted_at, INTERVIEW, NOW) is False


# Two near-identical backend postings. OLD_JOB is the slightly better match but 10 days
# old; NEW_JOB went up yesterday.
OLD_JOB = dict(make_job(
    job_id="greenhouse:acme:31", title="Backend Software Engineering Intern",
    description="Build REST APIs in Python. Store data in PostgreSQL. Deploy with Docker."),
    posted_at=days_ago(10))
NEW_JOB = dict(make_job(
    job_id="greenhouse:acme:32", title="Backend Engineering Intern",
    description="Build REST APIs in Python. Store data in PostgreSQL. Deploy with Docker. "
                "Write unit tests."), posted_at=days_ago(1))


def boost_rank(conn, skills, config=CONFIG, **kwargs):
    insert_jobs(conn, [OLD_JOB, NEW_JOB, UNRELATED_JOB, *FILLER_JOBS])
    results = matching.rank(RESUME, {}, conn, config, skills, now=NOW, **kwargs)
    return results, {r["job"]["id"]: r for r in results}


def test_new_posting_index_is_boosted(fake_model, conn, skills):
    _, by_id = boost_rank(conn, skills, sort_by="interview")
    new = by_id[NEW_JOB["id"]]
    assert new["is_new"] is True
    assert new["interview_index"] == min(100, round(new["score"] * new["accessibility"] * BOOST))
    assert new["interview_index"] > round(new["score"] * new["accessibility"])


def test_old_posting_index_is_not_boosted(fake_model, conn, skills):
    _, by_id = boost_rank(conn, skills, sort_by="interview")
    old = by_id[OLD_JOB["id"]]
    assert old["is_new"] is False
    assert old["interview_index"] == round(old["score"] * old["accessibility"])


def test_boost_can_flip_order_of_near_jobs(fake_model, conn, skills):
    results, by_id = boost_rank(conn, skills, sort_by="interview")
    old, new = by_id[OLD_JOB["id"]], by_id[NEW_JOB["id"]]
    assert old["score"] > new["score"]  # the old posting is the better match...
    # ...and would win on accessibility alone...
    assert round(new["score"] * new["accessibility"]) < old["interview_index"]
    # ...but the boost lifts the new posting above it.
    assert new["interview_index"] > old["interview_index"]
    ids = [r["job"]["id"] for r in results]
    assert ids.index(NEW_JOB["id"]) < ids.index(OLD_JOB["id"])


def test_boosted_index_is_capped_at_100(fake_model, conn, skills):
    big_boost = dict(CONFIG, interview=dict(INTERVIEW, new_posting_boost=5.0))
    _, by_id = boost_rank(conn, skills, config=big_boost, sort_by="interview")
    new = by_id[NEW_JOB["id"]]
    assert new["score"] * new["accessibility"] * 5.0 > 100  # would overflow without the cap
    assert new["interview_index"] == 100


def test_boost_does_not_change_match_score(fake_model, conn, skills):
    _, boosted = boost_rank(conn, skills, sort_by="interview")
    no_boost = dict(CONFIG, interview=dict(INTERVIEW, new_posting_boost=1.0))
    unboosted = {r["job"]["id"]: r for r in matching.rank(RESUME, {}, conn, no_boost, skills,
                                                          now=NOW, sort_by="interview")}
    for job_id in boosted:
        assert boosted[job_id]["score"] == unboosted[job_id]["score"]
    new_id = NEW_JOB["id"]
    assert boosted[new_id]["interview_index"] > unboosted[new_id]["interview_index"]


def test_match_sort_ignores_boost(fake_model, conn, skills):
    results, _ = boost_rank(conn, skills, sort_by="match")
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    ids = [r["job"]["id"] for r in results]
    assert ids.index(OLD_JOB["id"]) < ids.index(NEW_JOB["id"])  # better match stays first


# --- BM25 own-words floor (synthetic jobs) ----------------------------------

NORMAL_DESCRIPTIONS = [
    "Build payment ledgers in python, reconcile invoices, audit refunds and settle merchant payouts.",
    "Improve search ranking with java, tune indexes, measure relevance and crawl documents.",
    "Design billing dashboards in react, chart revenue, export reports and alert finance teams.",
    "Render vector maps with rust, simplify geometry, cache tiles and route delivery drivers.",
    "Train ads models using pytorch, forecast clicks, bid auctions and segment audiences.",
    "Operate kubernetes clusters, automate deployments, monitor latency and rotate certificates.",
]
# Real postings run to hundreds of words; job-specific filler words ("job0word7") stand in
# for that length so the median own-words score is typical.
NORMAL_JOBS = [make_job(job_id=f"greenhouse:acme:{i}", title="Backend Intern",
                        description=text + " " + " ".join(f"job{i}word{k}" for k in range(40)))
               for i, text in enumerate(NORMAL_DESCRIPTIONS)]
SHORT_JOB = make_job(job_id="greenhouse:acme:short", title="Robotics Intern", description="")


def unfloored_ratio(resume, jobs, i):
    """The old formula: raw / the job's own-words score, without the median floor."""
    from rank_bm25 import BM25Okapi
    docs = [tokenize(matching.job_text(job)) for job in jobs]
    bm25 = BM25Okapi(docs)
    raw = bm25.get_scores(sorted(set(tokenize(matching.resume_query_text(resume)))))[i]
    return raw / bm25.get_batch_scores(sorted(set(docs[i])), [i])[0]


def test_bm25_short_job_no_longer_gets_full_marks():
    resume = {"text": "robotics intern"}
    jobs = NORMAL_JOBS + [SHORT_JOB]
    short = len(NORMAL_JOBS)
    calibration = CONFIG["calibration"]
    assert unfloored_ratio(resume, jobs, short) / calibration["bm25_full"] >= 1  # old: 1.0
    assert matching.bm25_component(resume, jobs, calibration)[short] < 1.0


def test_bm25_floor_leaves_jobs_at_or_above_median_unchanged():
    # Job 0 is longer than the others, so its own-words score is above the median.
    jobs = [make_job(job_id="greenhouse:acme:long", title="Backend Intern",
                     description=NORMAL_JOBS[0]["description"] + " extra ledger reconciliation")]
    jobs += NORMAL_JOBS[1:] + [SHORT_JOB]
    resume = {"text": "python payment ledgers reconciliation"}
    score = matching.bm25_component(resume, jobs, {"bm25_full": 100.0})[0]  # no clamping
    assert score == pytest.approx(unfloored_ratio(resume, jobs, 0) / 100.0)


def test_bm25_component_empty_job_list():
    assert matching.bm25_component({"text": "python"}, [], CONFIG["calibration"]) == []


# --- Job skills cache -------------------------------------------------------

JOB_TEXT = "Software intern. Requirements: Python, SQL and Docker."


def test_job_skills_matches_extract_skills(skills):
    matching._cached_job_skills.cache_clear()
    assert matching.job_skills(JOB_TEXT, skills) == matching.extract_skills(JOB_TEXT, skills)


def test_job_skills_second_call_is_cache_hit(skills):
    matching._cached_job_skills.cache_clear()
    matching.job_skills(JOB_TEXT, skills)
    hits = matching._cached_job_skills.cache_info().hits
    matching.job_skills(JOB_TEXT, skills)
    assert matching._cached_job_skills.cache_info().hits == hits + 1


def test_job_skills_mutating_result_does_not_corrupt_cache(skills):
    matching._cached_job_skills.cache_clear()
    first = matching.job_skills(JOB_TEXT, skills)
    expected = list(first)
    first.append("cobol")
    assert matching.job_skills(JOB_TEXT, skills) == expected


def test_job_skills_different_skill_lists_do_not_share_results(skills):
    matching._cached_job_skills.cache_clear()
    python_only = [s for s in skills if s[0] == "python"]
    assert "docker" in matching.job_skills(JOB_TEXT, skills)
    assert "docker" not in matching.job_skills(JOB_TEXT, python_only)


def test_rank_default_top_n_is_20_and_none_returns_all(fake_model, conn, skills):
    # label/evaluate rely on the default; the web page passes top_n=None to get every job.
    jobs = [make_job(job_id=f"greenhouse:acme:{i}", title=f"Intern {i}",
                     description="Python and SQL APIs.") for i in range(25)]
    insert_jobs(conn, jobs)
    assert len(matching.rank(RESUME, {}, conn, CONFIG, skills)) == 20
    assert len(matching.rank(RESUME, {}, conn, CONFIG, skills, top_n=None)) == 25


# --- Company difficulty: more edge cases --------------------------------------

def test_normalize_company_ignores_case_spaces_and_punctuation():
    names = ["CVS Health", "cvs-health", " CVS  HEALTH. "]
    assert {matching.normalize_company(n) for n in names} == {"cvshealth"}


def test_normalize_company_keeps_different_companies_apart():
    assert matching.normalize_company("CVS Health") != matching.normalize_company("CVS")


def test_company_tiers_error_names_company_and_tier():
    with pytest.raises(ValueError) as error:
        matching.company_tiers({"companies": {"Big Co": "impossible"}})
    assert "Big Co" in str(error.value) and "impossible" in str(error.value)


@pytest.mark.parametrize("selectivity", [{}, {"companies": {}}])
def test_company_tiers_without_companies_is_empty(selectivity):
    assert matching.company_tiers(selectivity) == {}


def test_missing_companies_section_makes_everyone_unlisted():
    config = dict(CONFIG, selectivity={"very_hard": 0.4, "hard": 0.6, "moderate": 0.8,
                                       "unlisted": 0.9})
    assert matching.company_signal("Big Co", config) == (0.9, None, False)


# rank() with companies: the same posting text at a listed and an unlisted company.
SAME_TEXT = "Build APIs in Python. Store data in PostgreSQL. Deploy with Docker."
BIG_CO_JOB = dict(make_job(job_id="greenhouse:bigco:1", description=SAME_TEXT),
                  company="Big Co")
MID_CO_JOB = dict(make_job(job_id="greenhouse:midco:1", description=SAME_TEXT),
                  company="Mid Co.")
ACME_JOB = make_job(job_id="greenhouse:acme:1", description=SAME_TEXT)


def company_rank(conn, config=CONFIG, sort_by="interview"):
    """{company: result} for the three same-text jobs (the filler jobs are Acme too, so
    they are picked out by job id)."""
    insert_jobs(conn, [BIG_CO_JOB, MID_CO_JOB, ACME_JOB, UNRELATED_JOB, *FILLER_JOBS])
    results = matching.rank(RESUME, {}, conn, config, skills=load_skills(), sort_by=sort_by,
                            now=NOW)
    ids = {job["id"]: job["company"] for job in (BIG_CO_JOB, MID_CO_JOB, ACME_JOB)}
    return {ids[r["job"]["id"]]: r for r in results if r["job"]["id"] in ids}


def test_very_hard_company_gets_lower_interview_index(fake_model, conn):
    by_company = company_rank(conn)
    assert by_company["Big Co"]["interview_index"] < by_company["Acme"]["interview_index"]


def test_rank_sets_company_tier_and_sourced(fake_model, conn):
    by_company = company_rank(conn)
    tiers = {name: (r["company_tier"], r["company_tier_sourced"])
             for name, r in by_company.items()}
    assert tiers == {"Big Co": ("very_hard", True), "Mid Co.": ("moderate", False),
                     "Acme": (None, False)}


def test_rank_raises_on_tier_typo_even_without_jobs_from_that_company(fake_model, conn):
    typo = dict(CONFIG, selectivity=dict(CONFIG["selectivity"],
                                         companies={"Nobody Inc": "very hard"}))
    insert_jobs(conn, [ACME_JOB])
    with pytest.raises(ValueError, match="Nobody Inc"):
        matching.rank(RESUME, {}, conn, typo, load_skills(), sort_by="interview", now=NOW)


def test_company_tier_does_not_change_match_score(fake_model, conn):
    by_company = company_rank(conn, sort_by="match")
    assert by_company["Big Co"]["score"] == by_company["Acme"]["score"]
    assert by_company["Mid Co."]["score"] == by_company["Acme"]["score"]


# --- The real config.toml (read from disk; robust to more ratings being added) ----

def real_config():
    import tomllib
    from pathlib import Path
    with open(Path(__file__).resolve().parent.parent / "config.toml", "rb") as f:
        return tomllib.load(f)


INTERVIEW_SIGNALS = ("company", "required_skills", "degree", "grad_fit", "freshness",
                     "openings")


def test_real_interview_weights_sum_to_one():
    weights = real_config()["interview"]
    assert abs(sum(weights[s] for s in INTERVIEW_SIGNALS) - 1.0) < 1e-9


def test_real_company_weight_is_largest():
    weights = real_config()["interview"]
    assert all(weights["company"] > weights[s] for s in INTERVIEW_SIGNALS if s != "company")


def test_real_tier_values_are_ordered():
    s = real_config()["selectivity"]
    assert s["unlisted"] > s["moderate"] > s["hard"] > s["very_hard"]


def test_real_companies_all_have_valid_tiers():
    selectivity = real_config()["selectivity"]
    assert all(tier in matching.COMPANY_TIERS for tier in selectivity["companies"].values())
    matching.company_tiers(selectivity)  # and the app's own check agrees


def test_real_sourced_companies_are_rated():
    selectivity = real_config()["selectivity"]
    rated = {matching.normalize_company(n) for n in selectivity["companies"]}
    for name in selectivity.get("sources", {}):
        assert matching.normalize_company(name) in rated, name


# --- docs/company_selectivity_research.json ------------------------------------

def research():
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "docs" / "company_selectivity_research.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_research_has_method_and_100_companies():
    data = research()
    assert data["method"]
    assert len(data["companies"]) == 100


def test_research_figures_have_url_quote_and_quality():
    for company in research()["companies"]:
        for figure in company["figures"]:
            assert figure["url"] and figure["quote"], company["company"]
            assert figure["source_quality"] in {"official", "press", "unsourced"}


def test_sourced_config_companies_have_credible_research():
    by_name = {matching.normalize_company(c["company"]): c for c in research()["companies"]}
    for name in real_config()["selectivity"].get("sources", {}):
        company = by_name.get(matching.normalize_company(name))
        assert company is not None, name
        assert any(f["source_quality"] in {"official", "press"} for f in company["figures"]), name


# --- Pay-based company ratings: company_basis, [selectivity.basis] and the evidence file ---

def test_company_basis_looks_up_normalised_name():
    config = dict(CONFIG, selectivity=dict(CONFIG["selectivity"],
                                           basis={"Mid Co.": "intern pay ~$35/hr, 2 data points"}))
    assert matching.company_basis("mid co", config) == "intern pay ~$35/hr, 2 data points"
    assert matching.company_basis("Acme", config) is None


def test_company_basis_without_basis_table_is_none():
    assert "basis" not in CONFIG["selectivity"]
    assert matching.company_basis("Mid Co.", CONFIG) is None


def test_rank_sets_company_tier_basis(fake_model, conn):
    config = dict(CONFIG, selectivity=dict(CONFIG["selectivity"],
                                           basis={"Mid Co.": "intern pay ~$35/hr, 2 data points"}))
    by_company = company_rank(conn, config)
    assert {name: r["company_tier_basis"] for name, r in by_company.items()} == {
        "Big Co": None, "Mid Co.": "intern pay ~$35/hr, 2 data points", "Acme": None}


BASIS_PATTERN = r"^intern pay ~\$(\d+)/hr, (\d+) data points?$"


def test_real_basis_companies_are_rated():
    selectivity = real_config()["selectivity"]
    rated = {matching.normalize_company(n) for n in selectivity["companies"]}
    for name in selectivity.get("basis", {}):
        assert matching.normalize_company(name) in rated, name


def test_real_basis_texts_have_expected_format():
    import re
    for name, text in real_config()["selectivity"].get("basis", {}).items():
        assert re.match(BASIS_PATTERN, text), (name, text)


def test_real_every_rating_is_explained():
    """Every shipped rating rests on a published figure or on pay data, none is unexplained."""
    selectivity = real_config()["selectivity"]
    explained = {matching.normalize_company(n)
                 for n in [*selectivity.get("basis", {}), *selectivity.get("sources", {})]}
    for name in selectivity["companies"]:
        assert matching.normalize_company(name) in explained, name


def pay_evidence():
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "docs" / "company_pay_evidence.json"
    return json.loads(path.read_text(encoding="utf-8"))


def tier_for_pay(median):
    """The documented thresholds: >= $55 very_hard, $42-55 hard, $30-42 moderate."""
    if median >= 55:
        return "very_hard"
    if median >= 42:
        return "hard"
    if median >= 30:
        return "moderate"
    return None


@pytest.mark.parametrize("median, tier", [(55.0, "very_hard"), (54.99, "hard"), (42.0, "hard"),
                                          (41.99, "moderate"), (30.0, "moderate"),
                                          (29.99, None)])
def test_tier_for_pay_boundaries(median, tier):
    assert tier_for_pay(median) == tier


def test_real_basis_matches_pay_evidence():
    import re
    from decimal import ROUND_HALF_UP, Decimal
    selectivity = real_config()["selectivity"]
    tiers = matching.company_tiers(selectivity)
    evidence = {matching.normalize_company(c["company"]): c for c in pay_evidence()["companies"]}
    for name, text in selectivity.get("basis", {}).items():
        key = matching.normalize_company(name)
        company = evidence.get(key)
        assert company is not None and company["median_hourly_usd"] is not None, name
        median = company["median_hourly_usd"]
        assert tiers[key] == tier_for_pay(median), (name, median)
        dollars, points = map(int, re.match(BASIS_PATTERN, text).groups())
        rounded = int(Decimal(str(median)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        assert dollars == rounded, (name, median, text)
        assert points == len(company["pay_points"]), (name, text)


def test_pay_evidence_has_method_and_valid_points():
    import statistics
    data = pay_evidence()
    assert data["method"]
    for company in data["companies"]:
        points = company["pay_points"]
        for point in points:
            assert point["hourly_usd"] > 0, company["company"]
            assert point["source"] in {"posting", "ashby_api", "lever_api", "levels_fyi"}
            assert point.get("job_id") or point.get("url"), company["company"]
        if points:
            expected = statistics.median(p["hourly_usd"] for p in points)
            assert abs(company["median_hourly_usd"] - expected) <= 0.01, company["company"]
        else:
            assert company["median_hourly_usd"] is None, company["company"]


# --- Title-only jobs (synthetic rows shaped like the SpeedyApply table) -----

def title_only_job(title="Java Developer Intern", job_id="speedyapply:list:abc123"):
    return dict(make_job(title=title, job_id=job_id), source="speedyapply", title_only=1,
                on_list=1)


def test_title_only_skill_in_title_is_not_scored(fake_model, conn, skills):
    # "Java" in the title would otherwise be 1 of 1 job skills = 100%.
    resume = dict(RESUME, skills=["java", "python"])
    [result] = matching.score_jobs(resume, [title_only_job()], conn, CONFIG, skills)
    assert result["skill"] is None
    assert result["score"] == round(100 * (0.3 * result["bm25"] + 0.4 * result["embedding"]) / 0.7)


def test_title_only_embedding_text_adds_company():
    assert matching.embedding_text(title_only_job()) == "Java Developer Intern\nAcme"
    assert matching.embedding_text(make_job()) == matching.job_text(make_job())


def test_title_only_accessibility_leaves_out_required_skills(skills):
    resume = {"skills": [], "grad_year": None, "degree": None}
    access, missing = matching.accessibility({"job": title_only_job()}, resume, CONFIG, skills, NOW)
    assert missing == []
    # company 0.9 (unlisted), degree 1.0, grad 0.85, freshness 0.85, openings 0.9; no required skills
    expected = (0.35 * 0.9 + 0.15 * 1.0 + 0.10 * 0.85 + 0.10 * 0.85 + 0.05 * 0.9) / 0.75
    assert access == pytest.approx(expected)


def test_rank_labels_title_only_jobs(fake_model, conn, skills):
    insert_jobs(conn, [MATCHING_JOB, title_only_job(title="Software Engineering Intern")])
    results = {r["job"]["id"]: r for r in matching.rank(RESUME, {}, conn, CONFIG, skills)}
    assert results["speedyapply:list:abc123"]["labels"][0] == matching.TITLE_ONLY_LABEL
    assert matching.TITLE_ONLY_LABEL not in results[MATCHING_JOB["id"]]["labels"]


def test_title_only_skill_in_title_adds_nothing_beyond_bm25_and_embedding(fake_model, conn, skills):
    # Having the title's skill (java) or not changes only the skills fields, never the score.
    job = title_only_job()
    [with_java] = matching.score_jobs(dict(RESUME, skills=["java"]), [job], conn, CONFIG, skills)
    [without] = matching.score_jobs(dict(RESUME, skills=["python"]), [job], conn, CONFIG, skills)
    assert with_java["score"] == without["score"]


def test_title_only_required_skills_signal_not_used(skills):
    # A title-only job naming a skill the resume lacks reports no missing required skills
    # and gets the same accessibility as one whose title names no skill at all.
    resume = {"skills": [], "grad_year": None, "degree": None}
    named = matching.accessibility({"job": title_only_job("Kubernetes Intern")}, resume,
                                   CONFIG, skills, NOW)
    plain = matching.accessibility({"job": title_only_job("Software Intern")}, resume,
                                   CONFIG, skills, NOW)
    assert named == plain and named[1] == []


def test_title_only_job_not_excluded_by_unknowns(fake_model, conn, skills):
    insert_jobs(conn, [title_only_job(title="Software Engineering Intern")])
    resume = dict(RESUME, degree="bachelors", grad_year=2027)
    [result] = matching.rank(resume, {"work_auth": "needs_sponsorship"}, conn, CONFIG, skills)
    assert result["labels"] == [matching.TITLE_ONLY_LABEL, "work authorization not stated",
                                "grad date not stated"]


def test_title_only_job_cannot_outrank_matching_full_posting(fake_model, conn, skills):
    twin = dict(title_only_job(title=MATCHING_JOB["title"]), location="Boston, MA")
    full, title_only = matching.score_jobs(RESUME, [MATCHING_JOB, twin], conn, CONFIG, skills)
    assert full["score"] > title_only["score"]
    insert_jobs(conn, [MATCHING_JOB, twin])
    for sort_by in ("match", "interview"):
        [shown] = matching.rank(RESUME, {}, conn, CONFIG, skills, sort_by=sort_by)
        assert shown["job"]["id"] == MATCHING_JOB["id"]  # same company+title: grouped
