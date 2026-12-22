"""Score jobs 0-100 for a resume and drop the ones that clearly don't fit the student.

Two parts:
1. filter_jobs drops jobs with a CLEAR conflict (work authorization, graduation year,
   location). If a job doesn't say, it stays and gets a label like "grad date not stated".
2. score_jobs combines three signals into one honest score:
     bm25      - keyword overlap (rank-bm25)
     embedding - meaning overlap (sentence-transformers all-MiniLM-L6-v2)
     skills    - share of the job's listed skills that the resume has
   Each signal is mapped to 0-1 with FIXED anchors from config.toml [calibration], never
   rescaled per search, so a weak resume really does get low scores.
rank() runs score_jobs over ALL open jobs first and filters afterwards, so a job's score
never depends on the filter settings.
"""

import hashlib
import re

import numpy as np
from rank_bm25 import BM25Okapi

from db import open_jobs

from resume_parser import extract_skills

# --- Filtering --------------------------------------------------------------

# "will not sponsor", "unable to sponsor", "not able to provide sponsorship",
# "not eligible for immigration sponsorship": a negation, up to 3 words, then "sponsor".
NO_SPONSOR_RE = re.compile(
    r"\b(?:unable|not able|will not|won't|cannot|can't|do not|does not|not eligible for)"
    r"\s+(?:\w+\s+){0,3}?sponsor", re.I)
# Hedged wording, e.g. "the Company may not be able to employ candidates ... or support
# future H-1B sponsorship". Not clear enough to exclude, so it only adds a label.
MAYBE_NO_SPONSOR_RE = re.compile(r"\bmay not be able to\b.{0,200}?\bsponsor", re.I | re.S)
# "must be a U.S. citizen", "US citizenship is required": citizens only.
# Note "citizenship" alone is NOT enough: it appears in every equal-opportunity list.
US_CITIZEN_RE = re.compile(
    r"\b(?:U\.?S\.?|United States) citizen(?:ship)? (?:is )?required"
    r"|\bmust be an? (?:U\.?S\.?|United States) citizen", re.I)
# "U.S. Person Required", "must be a U.S. person". Export-control law counts citizens AND
# permanent residents (green-card holders) as "US persons", so this one admits both.
US_PERSON_RE = re.compile(
    r"\b(?:U\.?S\.?|United States) person (?:is )?required"
    r"|\bmust be an? (?:U\.?S\.?|United States) person", re.I)
# "Active US Security clearance, or eligibility ... to obtain a US Security clearance".
# Only US clearances: they need US citizenship, so they exclude permanent residents too.
# ("Security clearance" for a UK role does not.)
CLEARANCE_RE = re.compile(r"\b(?:U\.?S\.?|United States) (?:government )?security clearance", re.I)
# A clearance mention only excludes when the words right after it make it a requirement
# ("... is required", "... prior to start of internship") and no mention says it's optional
# ("is a plus but not required"). Palantir also lists it under "What We Value", so a bare
# mention is labelled, not excluded.
REQUIRED_RE = re.compile(r"(?<!not )\brequired\b|prior to (?:the )?start", re.I)
OPTIONAL_RE = re.compile(r"not required|a plus|beneficial|preferred|nice to have", re.I)


def job_text(job):
    """Title + description: what we search, embed and look for skills in."""
    return f"{job['title']}\n{job['description'] or ''}"


def check_work_auth(job, work_auth):
    """("exclude" | "keep", label or None) for the user's work authorization.

    work_auth is one of:
      "citizen"            - US citizen: fits every job
      "permanent_resident" - green card: no sponsorship needed, but can't get a clearance
      "needs_sponsorship"  - student visa, will need sponsorship
      "other"              - never excluded: we don't know enough, so we label instead
    """
    text = job_text(job)
    after_clearance = [text[m.end():m.end() + 120] for m in CLEARANCE_RE.finditer(text)]
    clearance_required = (any(REQUIRED_RE.search(w) for w in after_clearance)
                          and not any(OPTIONAL_RE.search(w) for w in after_clearance))

    if work_auth == "citizen":
        return "keep", None
    if clearance_required or US_CITIZEN_RE.search(text):
        if work_auth == "other":
            return "keep", "requires US citizenship / clearance"
        return "exclude", None
    if US_PERSON_RE.search(text):
        if work_auth == "other":
            return "keep", "requires US citizen / permanent resident"
        if work_auth == "needs_sponsorship":
            return "exclude", None
    if after_clearance:
        return "keep", "security clearance may be required"
    if work_auth == "permanent_resident":
        return "keep", None  # sponsorship rules don't apply to green-card holders
    if NO_SPONSOR_RE.search(text):
        if work_auth == "other":
            return "keep", "no visa sponsorship"
        return "exclude", None
    if MAYBE_NO_SPONSOR_RE.search(text):
        return "keep", "may not sponsor visas"
    if work_auth == "needs_sponsorship":
        return "keep", "work authorization not stated"
    return "keep", None


# A graduation keyword, then everything up to the end of the sentence (max 80 chars):
#   "Grad Year: Spring 2028", "graduating between December 2027 and June 2028",
#   "expected graduation date of Winter 2027 or Spring 2028", "Must be graduating in 2028."
# \b stops "undergraduate" from counting; [^.\n] stops at the end of the sentence.
GRAD_WINDOW_RE = re.compile(r"\b(?:graduat\w*|grad year)\b([^.\n]{0,80})", re.I)
YEAR_RE = re.compile(r"\b20\d\d\b")
OR_LATER_RE = re.compile(r"or later|or after|and later", re.I)  # "December 2027 or later"
# "by June 2028", "before Summer 2028" (but not "final internship before graduation")
BY_RE = re.compile(r"\b(?:by|before) (?:\w+ )?20\d\d|or earlier", re.I)


def grad_year_range(job):
    """(first, last) graduation year the job accepts, or None if it doesn't say.

    Every year mentioned in any graduation phrase counts, and everything between them:
    "2027 or 2028" and "between Dec 2027 and Summer 2028" both give (2027, 2028).
    Open-ended phrases ("or later", "by June 2028") leave that end unbounded.
    """
    low, high = None, None
    for match in GRAD_WINDOW_RE.finditer(job_text(job)):
        window = match.group(1)
        years = [int(y) for y in YEAR_RE.findall(window)]
        if not years:
            continue
        first = 0 if BY_RE.search(window) else min(years)
        last = 9999 if OR_LATER_RE.search(window) else max(years)
        low = first if low is None else min(low, first)
        high = last if high is None else max(high, last)
    return None if low is None else (low, high)


def check_graduation(job, grad_year):
    """Exclude only if the job names graduation years and the student's isn't one of them."""
    years = grad_year_range(job)
    if years is None:
        return "keep", "grad date not stated"
    if grad_year is None:
        return "keep", None  # we can't tell, so we don't exclude
    low, high = years
    return ("keep", None) if low <= grad_year <= high else ("exclude", None)


# Locations that don't name a place, e.g. Cloudflare lists "In-Office".
VAGUE_LOCATIONS = {"", "in-office", "in office", "on-site", "onsite", "hybrid", "flexible"}


def check_location(job, places, remote_ok):
    """Keep the job if any preferred place appears in its location, or it is remote and that's OK.

    Matching is a case-insensitive substring, so "New York" matches "New York, NY (HQ)".
    No places given means the student doesn't mind where, so nothing is filtered.
    """
    if not places:
        return "keep", None
    location = (job["location"] or "").strip().lower()
    if location in VAGUE_LOCATIONS:
        return "keep", "location unclear"
    if any(place.strip().lower() in location for place in places if place.strip()):
        return "keep", None
    if remote_ok and job["remote"]:
        return "keep", None
    return "exclude", None


def filter_jobs(jobs, resume, prefs):
    """List of (job, labels) for jobs without a clear conflict."""
    kept = []
    for job in jobs:
        checks = [
            check_work_auth(job, prefs.get("work_auth", "other")),
            check_graduation(job, resume.get("grad_year")),
            check_location(job, prefs.get("locations", []), prefs.get("remote_ok", True)),
        ]
        if all(decision == "keep" for decision, _ in checks):
            kept.append((job, [label for _, label in checks if label]))
    return kept


# --- Ranking signals --------------------------------------------------------

# Words so common they say nothing about fit. Kept short on purpose; BM25's IDF
# already gives little weight to words that appear in most jobs.
STOPWORDS = set("a an and are as at be by for from has have in is it of on or our that the "
                "this to we will with you your".split())
# Lowercase words, keeping "c++", "c#", "node.js" and ".net" as single tokens.
TOKEN_RE = re.compile(r"\.net\b|[a-z0-9]+(?:[+#]+|\.[a-z0-9]+)*")


def tokenize(text):
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def clamp01(x):
    return max(0.0, min(1.0, x))


def resume_query_text(resume):
    """Resume text for searching: the (possibly edited) skills, experience and projects
    from the review page first, then the full text, so the student's corrections count."""
    return "\n".join([", ".join(resume.get("skills", [])), resume.get("experience", ""),
                      resume.get("projects", ""), resume.get("text", "")])


def bm25_component(resume, jobs, calibration):
    """Per job, 0-1: how much of the job's own keyword score the resume reaches.

    raw  = BM25 score of the job for the resume's words
    full = BM25 score of the job for its own words (the best any query could do)
    raw / full is comparable between jobs and searches; bm25_full is the ratio we
    treat as a perfect keyword match (no resume repeats a whole job posting).
    """
    docs = [tokenize(job_text(job)) for job in jobs]
    bm25 = BM25Okapi(docs)
    raw = bm25.get_scores(sorted(set(tokenize(resume_query_text(resume)))))
    scores = []
    for i, doc in enumerate(docs):
        full = bm25.get_batch_scores(sorted(set(doc)), [i])[0]
        ratio = raw[i] / full if full > 0 else 0.0
        scores.append(clamp01(ratio / calibration["bm25_full"]))
    return scores


_model = None


def get_model():
    """Load the sentence-transformers model once, on first use (it takes a few seconds)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def job_embeddings(jobs, conn):
    """Normalised vector per job, from the `embeddings` table when the text hasn't changed.

    The cache key is the sha256 of the embedded text, so an edited posting is re-embedded.
    Note: the model only reads the first 256 word pieces, roughly the title and the
    opening paragraphs; the rest of a long description doesn't affect the vector.
    """
    cached = {row["job_id"]: row for row in conn.execute("SELECT * FROM embeddings")}
    vectors, missing = {}, []
    for job in jobs:
        text = job_text(job)
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        row = cached.get(job["id"])
        if row and row["text_hash"] == text_hash:
            vectors[job["id"]] = np.frombuffer(row["vector"], dtype=np.float32)
        else:
            missing.append((job["id"], text, text_hash))

    if missing:
        new = get_model().encode([text for _, text, _ in missing], normalize_embeddings=True)
        for (job_id, _, text_hash), vector in zip(missing, new):
            vector = vector.astype(np.float32)
            vectors[job_id] = vector
            conn.execute("INSERT OR REPLACE INTO embeddings (job_id, text_hash, vector) "
                         "VALUES (?, ?, ?)", (job_id, text_hash, vector.tobytes()))
        conn.commit()
    return [vectors[job["id"]] for job in jobs]


def embedding_component(resume, jobs, conn, calibration):
    """Per job, 0-1: cosine similarity mapped linearly from [cosine_low, cosine_high].

    MiniLM gives even unrelated texts a cosine around 0.1-0.2, so raw cosine would
    flatter weak resumes; the anchors set what counts as "no match" and "great match".
    """
    resume_vector = get_model().encode(resume_query_text(resume), normalize_embeddings=True)
    low, high = calibration["cosine_low"], calibration["cosine_high"]
    return [clamp01((float(np.dot(resume_vector, v)) - low) / (high - low))
            for v in job_embeddings(jobs, conn)]


def skills_component(resume_skills, job_skills):
    """(share of the job's skills the resume has or None, matched, missing)."""
    have = {s.lower() for s in resume_skills}
    matched = [s for s in job_skills if s in have]
    missing = [s for s in job_skills if s not in have]
    share = len(matched) / len(job_skills) if job_skills else None
    return share, matched, missing


# --- Combining --------------------------------------------------------------


def score_jobs(resume, jobs, conn, config, skills):
    """Score every job; returns dicts {job, bm25, embedding, skill, score, matched_skills,
    missing_skills}. Components are 0-1 (skill is None if the job names no known skills);
    score is the weighted sum as a 0-100 int."""
    if not jobs:
        return []
    weights, calibration = config["ranking"], config["calibration"]
    bm25 = bm25_component(resume, jobs, calibration)
    embedding = embedding_component(resume, jobs, conn, calibration)

    results = []
    for job, b, e in zip(jobs, bm25, embedding):
        skill, matched, missing = skills_component(resume.get("skills", []),
                                                   extract_skills(job_text(job), skills))
        total = weights["bm25"] * b + weights["embedding"] * e
        if skill is None:
            # Nothing to compare skills against: share the skills weight out between
            # the other two signals instead of counting it as a zero.
            total /= weights["bm25"] + weights["embedding"]
        else:
            total += weights["skills"] * skill
        results.append({"job": dict(job), "bm25": b, "embedding": e, "skill": skill,
                        "score": round(100 * total), "matched_skills": matched,
                        "missing_skills": missing})
    return results


# Which number to sort by; "bm25" and "embedding" exist so evaluate.py can compare methods.
SORT_KEYS = {"combined": "score", "bm25": "bm25", "embedding": "embedding"}


def sort_results(results, method="combined"):
    """Highest first by the chosen method."""
    return sorted(results, key=lambda r: r[SORT_KEYS[method]], reverse=True)


def group_duplicates(results):
    """Collapse the same posting listed in several cities into one result.

    `results` must already be sorted best first, so the first result seen for a
    (company, title) is the one we keep. Its "locations" key lists every distinct
    location in the group, joined with "; ". The job dict itself is left untouched.
    """
    groups = {}  # (company, title) -> kept result; dicts keep insertion (= score) order
    for result in results:
        job = result["job"]
        key = (job["company"], job["title"])
        if key not in groups:
            groups[key] = {**result, "locations": []}
        location = job["location"]
        if location and location not in groups[key]["locations"]:
            groups[key]["locations"].append(location)
    for result in groups.values():
        result["locations"] = "; ".join(result["locations"])
    return list(groups.values())


def rank(resume, prefs, conn, config, skills, top_n=20, method="combined"):
    """The whole pipeline: score all open jobs -> filter -> sort -> group same postings ->
    top_n, each with labels.

    Scoring comes BEFORE filtering on purpose: BM25's word statistics (how rare a word
    is) are computed over the jobs it is given, so scoring every open job means a job's
    score never changes with the location or work-authorization settings.
    """
    jobs = open_jobs(conn)
    results = score_jobs(resume, jobs, conn, config, skills)
    labels = {job["id"]: job_labels for job, job_labels in filter_jobs(jobs, resume, prefs)}
    kept = [{**r, "labels": labels[r["job"]["id"]]} for r in results if r["job"]["id"] in labels]
    return group_duplicates(sort_results(kept, method))[:top_n]
