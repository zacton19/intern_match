"""Hand-label how well jobs fit a resume, for evaluate.py.

    python label.py path/to/resume.pdf [--per-method 10] [--labels labels.csv]

Which jobs get shown (pooling): the top N jobs from EACH ranking method (keyword-only,
embeddings-only, combined), merged and shuffled. Labelling only the combined top 10 would
favour the combined method; pooling gives every method's picks a fair chance, and the
shuffle hides which method found a job so it can't sway the label.

No filters are applied (graduation, location, work authorization): evaluation measures
how well each method RANKS jobs, not whether the filters are right.

Each answer is appended to labels.csv straight away (resume, job_id, label, labeled_at),
so quitting loses nothing. Only the resume's file name is stored, never its text.
"""

import argparse
import csv
import random
import tomllib
from datetime import datetime
from pathlib import Path

import db
from matching import score_jobs, sort_results
from resume_parser import load_skills, parse_resume

ROOT = Path(__file__).parent
FIELDS = ["resume", "job_id", "label", "labeled_at"]
METHODS = ["bm25", "embedding", "combined"]
PROMPT = "Relevance 0-3 (0 not relevant, 1 somewhat, 2 good, 3 great), s=skip, q=quit: "


def load_config():
    with open(ROOT / "config.toml", "rb") as f:
        return tomllib.load(f)


def read_labels(path):
    """All rows of the labels file as dicts, or [] if it doesn't exist yet."""
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_label(path, resume_name, job_id, label):
    """Add one row; the header is written only when the file is first created."""
    is_new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({"resume": resume_name, "job_id": job_id, "label": label,
                         "labeled_at": datetime.now().isoformat(timespec="seconds")})


def build_pool(results, per_method):
    """Union of each method's top `per_method` results, shuffled."""
    pool = {}
    for method in METHODS:
        for result in sort_results(results, method)[:per_method]:
            pool[result["job"]["id"]] = result["job"]
    jobs = list(pool.values())
    random.shuffle(jobs)
    return jobs


def ask(job, number, total):
    """Show one job and return "0".."3", "s" or "q"."""
    description = " ".join((job["description"] or "").split())[:600]
    print(f"\n--- {number}/{total} ---")
    print(f"{job['title']} | {job['company']} | {job['location'] or 'location not given'}")
    print(description + ("..." if len(description) == 600 else ""))
    while True:
        try:
            answer = input(PROMPT).strip().lower()
        except EOFError:
            return "q"  # input ran out (e.g. piped stdin): stop cleanly
        if answer in {"0", "1", "2", "3", "s", "q"}:
            return answer
        print("Please type 0, 1, 2, 3, s or q.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("resume", type=Path, help="resume PDF")
    parser.add_argument("--per-method", type=int, default=10,
                        help="top N jobs taken from each method (default 10)")
    parser.add_argument("--labels", type=Path, default=ROOT / "labels.csv")
    args = parser.parse_args()

    config = load_config()
    skills = load_skills()
    resume = parse_resume(args.resume.read_bytes(), skills)
    resume_name = args.resume.stem

    conn = db.connect(ROOT / config["database"]["path"])
    results = score_jobs(resume, db.open_jobs(conn), conn, config, skills)
    conn.close()

    done = {row["job_id"] for row in read_labels(args.labels) if row["resume"] == resume_name}
    todo = [job for job in build_pool(results, args.per_method) if job["id"] not in done]
    print(f"{len(todo)} jobs to label for '{resume_name}' ({len(done)} already labelled).")

    saved = 0
    for number, job in enumerate(todo, start=1):
        answer = ask(job, number, len(todo))
        if answer == "q":
            break
        if answer != "s":
            append_label(args.labels, resume_name, job["id"], int(answer))
            saved += 1
    print(f"\nSaved {saved} new labels to {args.labels}.")


if __name__ == "__main__":
    main()
