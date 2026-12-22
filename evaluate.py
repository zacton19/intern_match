"""Compare keyword-only, embeddings-only and combined ranking with NDCG@10.

    python evaluate.py path/to/resumes_folder [--labels labels.csv]

For every resume PDF in the folder that has hand labels (made with label.py), the
labelled jobs are ordered by each method and the order is graded against the labels.
Only real labels are used: a resume with too few labels, or none that are relevant,
is skipped with a reason instead of getting a made-up number.

NDCG@10 in one paragraph: walk down a method's order; a job with label rel is worth
2^rel - 1 points, divided by log2(rank + 1) so the top places count most (DCG). Divide
by the DCG of the best possible order of the same labels (IDCG). 1.0 = perfect order.
"""

import argparse
import math
from pathlib import Path

import db
from label import METHODS, ROOT, load_config, read_labels
from matching import score_jobs, sort_results
from resume_parser import load_skills, parse_resume

K = 10
MIN_LABELS = 10  # fewer labels than K would make NDCG@10 trivially easy


def dcg(rels, k):
    """Discounted cumulative gain of the first k relevance labels, in ranked order."""
    return sum((2 ** rel - 1) / math.log2(rank + 1)
               for rank, rel in enumerate(rels[:k], start=1))


def ndcg(ranked_rels, k):
    """DCG of this order / DCG of the ideal order; None if every label is 0 (undefined)."""
    ideal = dcg(sorted(ranked_rels, reverse=True), k)
    return dcg(ranked_rels, k) / ideal if ideal > 0 else None


def labels_by_resume(rows):
    """{resume name: {job_id: label}}; a later row for the same pair replaces an earlier one."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["resume"], {})[row["job_id"]] = int(row["label"])
    return grouped


def evaluate_resume(pdf_path, labels, conn, config, skills):
    """({method: NDCG@10}, labels used) for one resume, or a string saying why it was skipped."""
    by_id = {row["id"]: row for row in conn.execute("SELECT * FROM jobs")}
    labelled = [by_id[job_id] for job_id in labels if job_id in by_id]
    gone = len(labels) - len(labelled)
    if gone:
        print(f"  {pdf_path.stem}: {gone} labelled job(s) no longer in the database, ignored")
    if len(labelled) < MIN_LABELS:
        return f"only {len(labelled)} usable labels (need {MIN_LABELS})"
    if all(labels[job["id"]] == 0 for job in labelled):
        return "every label is 0, so NDCG is undefined"

    # Score the labelled jobs together with all open jobs: the app and label.py also score
    # every open job (before filtering), so BM25's word statistics match theirs (apart
    # from any labelled jobs that have closed since, which are added back here).
    labelled_ids = {job["id"] for job in labelled}
    jobs = labelled + [job for job in db.open_jobs(conn) if job["id"] not in labelled_ids]
    resume = parse_resume(pdf_path.read_bytes(), skills)
    results = [r for r in score_jobs(resume, jobs, conn, config, skills)
               if r["job"]["id"] in labelled_ids]

    scores = {}
    for method in METHODS:
        ranked_rels = [labels[r["job"]["id"]] for r in sort_results(results, method)]
        scores[method] = ndcg(ranked_rels, K)
    return scores, len(labelled)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="folder with the labelled resume PDFs")
    parser.add_argument("--labels", type=Path, default=ROOT / "labels.csv")
    args = parser.parse_args()

    labels = labels_by_resume(read_labels(args.labels))
    if not labels:
        print(f"No labels found in {args.labels}. Label some jobs first: "
              "python label.py path/to/resume.pdf")
        return

    config = load_config()
    skills = load_skills()
    conn = db.connect(ROOT / config["database"]["path"])
    per_method = {method: [] for method in METHODS}
    used_labels = 0
    pdfs = {pdf.stem: pdf for pdf in sorted(args.folder.glob("*.pdf"))}
    for name in sorted(set(labels) - set(pdfs)):
        print(f"  {name}: has labels but no {name}.pdf in {args.folder}, skipped")

    for name, pdf in pdfs.items():
        if name not in labels:
            continue
        result = evaluate_resume(pdf, labels[name], conn, config, skills)
        if isinstance(result, str):
            print(f"  {name}: skipped, {result}")
            continue
        scores, used = result
        for method, score in scores.items():
            per_method[method].append(score)
        used_labels += used
    conn.close()

    resumes = len(per_method["combined"])
    if resumes == 0:
        print("No resume qualified for evaluation, so there are no NDCG numbers to report.")
        return
    print(f"\n{'method':<10} {'mean NDCG@10':>12} {'resumes':>8} {'labels':>7}")
    for method in METHODS:
        mean = sum(per_method[method]) / resumes
        print(f"{method:<10} {mean:>12.3f} {resumes:>8} {used_labels:>7}")


if __name__ == "__main__":
    main()
