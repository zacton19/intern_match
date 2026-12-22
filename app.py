"""The web app: upload a resume -> check what we parsed -> see the best-matching internships.

Three pages, no accounts, nothing saved:
  GET  /         drop zone for the PDF
  POST /review   parse the PDF in memory, show editable fields + preferences
  POST /results  rank jobs with the (possibly corrected) fields, by best match or
                 by interview chance
The resume text travels from /review to /results in a hidden form field, so the
server never keeps a copy of it.
"""

import tomllib
from pathlib import Path

from flask import Flask, render_template, request

import db
import matching
from resume_parser import load_skills, parse_resume

ROOT = Path(__file__).parent
MAX_UPLOAD_MB = 5
PAGE_SIZE = 20  # results shown at first, and how many more each "View more" click reveals

with open(ROOT / "config.toml", "rb") as f:
    CONFIG = tomllib.load(f)
SKILLS = load_skills()  # compiled once at startup, reused for every request
DB_PATH = ROOT / CONFIG["database"]["path"]

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
WORK_AUTH_OPTIONS = [
    ("citizen", "US citizen"),
    ("permanent_resident", "US permanent resident"),
    ("needs_sponsorship", "Student visa / will need sponsorship"),
    ("other", "Other / prefer not to say"),
]
DEGREE_OPTIONS = [("bachelors", "Bachelor's"), ("masters", "Master's"), ("phd", "PhD")]
SORT_OPTIONS = [("match", "Best match"), ("interview", "Interview chance")]
# "Found on ..." text per jobs.source. Title-only jobs (source "speedyapply") get their
# own wording in results.html.
SOURCE_NAMES = {"greenhouse": "Greenhouse", "lever": "Lever", "lever_eu": "Lever",
                "ashby": "Ashby", "workable": "Workable", "smartrecruiters": "SmartRecruiters"}

app = Flask(__name__)
# Flask rejects bigger requests before our code runs and raises a 413 error.
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


@app.errorhandler(413)
def too_large(_error):
    return render_template("index.html", error=f"That file is over {MAX_UPLOAD_MB} MB. "
                                                 "Please upload a smaller PDF."), 413


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/review")
def review():
    """Check the upload is a real PDF, parse it in memory and show the editable fields."""
    upload = request.files.get("resume")
    if upload is None or upload.filename == "":
        return render_template("index.html", error="Please choose a PDF resume first."), 400
    data = upload.read()  # bytes in memory only; never written to disk
    # Check both the name and the first bytes: anyone can rename a file to .pdf.
    if not upload.filename.lower().endswith(".pdf") or not data.startswith(b"%PDF"):
        return render_template("index.html", error="That doesn't look like a PDF. "
                                                   "Please upload your resume as a PDF."), 400
    try:
        resume = parse_resume(data, SKILLS)
    except Exception:  # pymupdf raises various errors for damaged files
        return render_template("index.html", error="We couldn't read that PDF. "
                                                   "It may be damaged; try exporting it again."), 400
    if not resume["text"].strip():
        return render_template("index.html", error="We found no text in that PDF. It may be a "
                                                   "scanned image; please upload a PDF with "
                                                   "selectable text."), 400
    return render_template("review.html", resume=resume, months=MONTHS,
                           work_auth_options=WORK_AUTH_OPTIONS, degree_options=DEGREE_OPTIONS,
                           sort_options=SORT_OPTIONS)


def split_commas(value):
    """'Python, SQL ,' -> ['Python', 'SQL']"""
    return [part.strip() for part in value.split(",") if part.strip()]


def to_int(value):
    """Form fields arrive as strings; blank or junk means 'unknown'."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@app.post("/results")
def results():
    """Rebuild the resume and preferences from the review form and rank the jobs."""
    form = request.form
    resume = {
        "text": form.get("text", ""),
        "skills": [skill.lower() for skill in split_commas(form.get("skills", ""))],
        "grad_year": to_int(form.get("grad_year")),
        "grad_month": to_int(form.get("grad_month")),
        # Blank ("Unknown") or tampered values mean we don't know the degree.
        "degree": form.get("degree") if form.get("degree") in dict(DEGREE_OPTIONS) else None,
        "experience": form.get("experience", ""),
        "projects": form.get("projects", ""),
    }
    prefs = {
        "locations": split_commas(form.get("locations", "")),
        "remote_ok": form.get("remote_ok") == "on",  # unchecked boxes aren't sent at all
        "work_auth": form.get("work_auth"),
    }
    # A missing or tampered value means we don't know, which filters like "Other".
    if prefs["work_auth"] not in [value for value, _ in WORK_AUTH_OPTIONS]:
        prefs["work_auth"] = "other"
    sort_by = "interview" if form.get("sort_by") == "interview" else "match"
    conn = db.connect(DB_PATH)  # one connection per request; sqlite connections aren't shared
    try:
        # Rank every job that passed the filters once; the page shows PAGE_SIZE at a time.
        matches = matching.rank(resume, prefs, conn, CONFIG, SKILLS, top_n=None, sort_by=sort_by)
    finally:
        conn.close()
    new_days = CONFIG["interview"]["new_posting_days"]
    return render_template("results.html", matches=matches, sort_by=sort_by, new_days=new_days,
                           page_size=PAGE_SIZE, source_names=SOURCE_NAMES)


if __name__ == "__main__":
    app.run(port=5000, debug=False)
