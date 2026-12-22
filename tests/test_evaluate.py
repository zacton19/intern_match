"""Tests for label.py and evaluate.py. Every job, resume and label here is synthetic
(written for these tests) and lives only in pytest's tmp_path, so no real labels.csv is
ever created. A tiny fake encoder replaces the sentence-transformers model."""

import hashlib
import math
import sys

import numpy as np
import pymupdf
import pytest

import db
import evaluate
import label
import matching
from evaluate import dcg, evaluate_resume, labels_by_resume, ndcg
from label import append_label, build_pool, read_labels
from resume_parser import load_skills

CONFIG = {
    "ranking": {"bm25": 0.3, "embedding": 0.4, "skills": 0.3},
    "calibration": {"bm25_full": 0.15, "cosine_low": 0.20, "cosine_high": 0.70},
}

# --- NDCG -------------------------------------------------------------------


def test_dcg_hand_computed():
    assert dcg([3, 2], 10) == pytest.approx(7 + 3 / math.log2(3))


def test_ndcg_perfect_order_is_one():
    assert ndcg([3, 2, 1, 0], 10) == pytest.approx(1.0)


def test_ndcg_hand_computed():
    # DCG = 0 + 3/log2(3) + 7/2 = 5.3928; ideal [3,2,0] = 7 + 3/log2(3) = 8.8928
    assert ndcg([0, 2, 3], 10) == pytest.approx(0.6064, abs=1e-4)


def test_ndcg_all_zero_is_undefined():
    assert ndcg([0, 0, 0], 10) is None


def test_ndcg_empty_is_undefined():
    assert dcg([], 10) == 0
    assert ndcg([], 10) is None


def test_k_cuts_off_rank_11():
    assert dcg([0] * 10 + [3], 10) == 0


# --- Labels file ------------------------------------------------------------


def test_labels_by_resume_groups_and_later_duplicate_wins():
    rows = [{"resume": "a", "job_id": "j1", "label": "1"},
            {"resume": "b", "job_id": "j1", "label": "3"},
            {"resume": "a", "job_id": "j1", "label": "2"}]
    assert labels_by_resume(rows) == {"a": {"j1": 2}, "b": {"j1": 3}}


def test_read_labels_missing_file(tmp_path):
    assert read_labels(tmp_path / "labels.csv") == []


def test_append_and_read_round_trip_header_once(tmp_path):
    path = tmp_path / "labels.csv"
    append_label(path, "alice", "greenhouse:acme:1", 3)
    append_label(path, "alice", "greenhouse:acme:2", 0)
    rows = read_labels(path)
    assert [(r["resume"], r["job_id"], r["label"]) for r in rows] == [
        ("alice", "greenhouse:acme:1", "3"), ("alice", "greenhouse:acme:2", "0")]
    assert path.read_text(encoding="utf-8").count("resume,job_id") == 1


# --- Pooling ----------------------------------------------------------------


def result(job_id, bm25, embedding, score):
    return {"job": {"id": job_id}, "bm25": bm25, "embedding": embedding, "score": score}


def test_build_pool_is_union_of_each_methods_top_n():
    results = [result("kw", 0.9, 0.1, 10), result("emb", 0.1, 0.9, 20),
               result("comb", 0.2, 0.2, 90), result("none", 0.0, 0.0, 0)]
    ids = [job["id"] for job in build_pool(results, per_method=1)]
    assert sorted(ids) == ["comb", "emb", "kw"]  # each method's top job, no duplicates


def test_build_pool_has_no_duplicates():
    results = [result("best", 0.9, 0.9, 90), result("other", 0.1, 0.1, 10)]
    ids = [job["id"] for job in build_pool(results, per_method=1)]
    assert ids == ["best"]


# --- Evaluation on a tmp database -------------------------------------------


class FakeModel:
    """Bag-of-words vector over 64 hashed buckets, deterministic (sha256)."""

    def encode(self, texts, normalize_embeddings=True):
        def vector(text):
            v = np.zeros(64, dtype=np.float32)
            for token in matching.tokenize(text):
                v[hashlib.sha256(token.encode()).digest()[0] % 64] += 1
            norm = np.linalg.norm(v)
            return v / norm if norm else v
        return vector(texts) if isinstance(texts, str) else np.array([vector(t) for t in texts])


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(matching, "get_model", lambda: FakeModel())


@pytest.fixture(scope="module")
def skills():
    return load_skills()


JOB_TEXTS = ["Python Django backend", "React JavaScript frontend", "Java Spring services",
             "SQL data pipelines", "Kubernetes Docker infrastructure", "Machine learning PyTorch",
             "iOS Swift mobile", "C++ embedded firmware", "Go microservices", "AWS cloud tooling",
             "Rust systems programming", "Pastry and baking"]
JOB_IDS = [f"greenhouse:acme:{i}" for i in range(len(JOB_TEXTS))]


def make_db(path):
    conn = db.connect(path)
    for job_id, text in zip(JOB_IDS, JOB_TEXTS):
        conn.execute("INSERT INTO jobs (id, source, company, external_id, title, description, "
                     "apply_url, first_seen, last_seen) VALUES (?, 'greenhouse', 'Acme', ?, ?, ?, "
                     "'https://example.com', '2026-12-01', '2026-12-01')",
                     (job_id, job_id.split(":")[-1], f"{text} Intern", f"Work on {text}."))
    conn.commit()
    return conn


def make_resume_pdf(path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Skills\nPython, Django, SQL", fontsize=10)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def setup(tmp_path):
    conn = make_db(tmp_path / "jobs.db")
    pdf = make_resume_pdf(tmp_path / "alice.pdf")
    yield conn, pdf
    conn.close()


def test_evaluate_resume_too_few_labels(setup, skills):
    conn, pdf = setup
    labels = {job_id: 1 for job_id in JOB_IDS[:9]}
    assert "only 9 usable labels" in evaluate_resume(pdf, labels, conn, CONFIG, skills)


def test_evaluate_resume_all_zero_labels(setup, skills):
    conn, pdf = setup
    labels = {job_id: 0 for job_id in JOB_IDS}
    assert "every label is 0" in evaluate_resume(pdf, labels, conn, CONFIG, skills)


def test_evaluate_resume_scores_each_method(setup, skills):
    conn, pdf = setup
    labels = {job_id: i % 4 for i, job_id in enumerate(JOB_IDS)}
    scores, used = evaluate_resume(pdf, labels, conn, CONFIG, skills)
    assert used == len(JOB_IDS)
    assert set(scores) == {"bm25", "embedding", "combined"}
    assert all(0 <= s <= 1 for s in scores.values())


def test_evaluate_resume_reports_missing_jobs(setup, skills, capsys):
    conn, pdf = setup
    labels = {job_id: 1 for job_id in JOB_IDS} | {"greenhouse:gone:1": 3}
    evaluate_resume(pdf, labels, conn, CONFIG, skills)
    assert "1 labelled job(s) no longer in the database" in capsys.readouterr().out


def run_evaluate(monkeypatch, tmp_path, labels_path):
    monkeypatch.setattr(evaluate, "load_config",
                        lambda: CONFIG | {"database": {"path": str(tmp_path / "jobs.db")}})
    monkeypatch.setattr(sys, "argv", ["evaluate.py", str(tmp_path), "--labels", str(labels_path)])
    evaluate.main()


def test_main_without_labels_prints_no_numbers(tmp_path, monkeypatch, capsys):
    run_evaluate(monkeypatch, tmp_path, tmp_path / "labels.csv")
    out = capsys.readouterr().out
    assert "No labels found" in out
    assert "NDCG@10" not in out


def test_main_prints_table_for_labelled_resume(setup, tmp_path, monkeypatch, capsys):
    labels_path = tmp_path / "labels.csv"
    for i, job_id in enumerate(JOB_IDS):
        append_label(labels_path, "alice", job_id, i % 4)
    run_evaluate(monkeypatch, tmp_path, labels_path)
    out = capsys.readouterr().out
    assert "mean NDCG@10" in out
    for method in ("bm25", "embedding", "combined"):
        assert method in out


# --- label.py interactive loop ----------------------------------------------


def run_label(monkeypatch, tmp_path, answers):
    monkeypatch.setattr(label, "load_config",
                        lambda: CONFIG | {"database": {"path": str(tmp_path / "jobs.db")}})
    monkeypatch.setattr(label.random, "shuffle", lambda items: None)  # keep a fixed order
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))
    labels_path = tmp_path / "labels.csv"
    monkeypatch.setattr(sys, "argv", ["label.py", str(tmp_path / "alice.pdf"),
                                      "--labels", str(labels_path)])
    label.main()
    return labels_path


def test_label_saves_only_answered_rows(setup, tmp_path, monkeypatch):
    labels_path = run_label(monkeypatch, tmp_path, ["2", "s", "q"])
    rows = read_labels(labels_path)
    assert len(rows) == 1
    assert rows[0]["resume"] == "alice" and rows[0]["label"] == "2"
    assert rows[0]["job_id"] in JOB_IDS


def test_label_quit_immediately_creates_no_file(setup, tmp_path, monkeypatch):
    labels_path = run_label(monkeypatch, tmp_path, ["q"])
    assert not labels_path.exists()
