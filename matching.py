"""Score jobs 0-100 for a resume and drop the ones that clearly don't fit the student.

Three parts:
1. filter_jobs drops jobs with a CLEAR conflict (work authorization, graduation year,
   location, degree level). If a job doesn't say, it stays and gets a label like
   "grad date not stated".
2. score_jobs combines three signals into one honest score:
     bm25      - keyword overlap (rank-bm25)
     embedding - meaning overlap (sentence-transformers all-MiniLM-L6-v2)
     skills    - share of the job's listed skills that the resume has
   Each signal is mapped to 0-1 with FIXED anchors from config.toml [calibration], never
   rescaled per search, so a weak resume really does get low scores.
3. accessibility turns company difficulty (the owner's ratings in config.toml) and
   posting signals (degree, grad year, required skills, posting age, openings) into a 0-1
   factor; interview_index = match score * accessibility, times a small boost for postings
   under 3 days old (capped at 100). It is an estimate, not a probability.
rank() runs score_jobs over ALL open jobs first and filters afterwards, so a job's score
never depends on the filter settings.
"""

import functools
import hashlib
import re
import statistics
from datetime import datetime, timezone

import numpy as np
from rank_bm25 import BM25Okapi

from db import open_jobs

from resume_parser import DEGREE_ORDER, degrees_mentioned, extract_skills


@functools.lru_cache(maxsize=4096)
def _cached_job_skills(text, skills):
    return tuple(extract_skills(text, skills))


def job_skills(text, skills):
    """extract_skills for JOB text, remembered between searches.

    Running ~100 skill regexes over every long posting, twice per search (all skills and
    required skills), was most of a search's time. Job texts rarely change between
    searches, so each result is kept in memory. Resume skills are not cached: they come
    from the review form and change with every search.

    The cache key is the exact text plus the skills patterns as a tuple. Compiled regexes
    are hashable and compare equal by pattern and flags, so a different skills list (as in
    tests) can never reuse another list's results, and an edited posting is a new key.
    maxsize bounds memory: each job uses two entries (full text, required part), so 4096
    holds about 2000 jobs (we have ~1060); the least recently used entries go first.
    """
    return list(_cached_job_skills(text, tuple(skills)))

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
    """Title + description: what we search and look for skills in."""
    return f"{job['title']}\n{job['description'] or ''}"


TITLE_ONLY_LABEL = "title only: limited info, score is rough"


def is_title_only(job):
    """True for a job built from the SpeedyApply table alone (no description).
    Jobs written by hand in tests may not have the column, so a missing key means False."""
    return "title_only" in job.keys() and bool(job["title_only"])


def embedding_text(job):
    """What we embed: job_text, plus the company name for title-only jobs, whose title
    alone ("Software Intern") says almost nothing about the work."""
    if is_title_only(job):
        return f"{job['title']}\n{job['company']}"
    return job_text(job)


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


# A phrase that states who may apply, e.g. "Currently pursuing a Master's or Ph.D.",
# "Currently enrolled in a PhD program", "Working towards a M.S. or Ph.D.", "Possess or are
# pursuing a PhD", "through pursuit of a Bachelor's or Master's degree", "You will graduate
# in fall 2027 or spring 2028 with a Master's or PhD degree". The 60 characters after it
# (same line) are where we look for degree names; no "." stop, because "M.S." has dots.
DEGREE_REQUIREMENT_RE = re.compile(
    r"\b(?:pursuing|pursuit of|enrolled in|working towards?|graduate[^.\n]{0,40}? with)"
    r"([^\n]{0,60})", re.I)
# A higher degree that is wanted but not required: "PhD preferred", "Master's or PhD
# preferred", "Graduate degrees are preferred, but not a must".
DEGREE_PREFERRED_RE = re.compile(
    r"\b(ph\.?\s?d|master['’]?s|graduate degrees?)\b[^.\n]{0,30}?\b(?:preferred|a plus)\b", re.I)


def job_degree_level(job):
    """(level, "clear" | "preferred") for a job aimed above a bachelor's, or None.

    "clear": the title names the degree ("PhD Intern", "Master's Machine Learning Engineer,
    Intern"), or a requirement phrase lists only higher degrees ("Currently pursuing a
    PhD"). The level is the LOWEST degree the posting accepts anywhere, so "PhD Software
    Engineer Intern" whose text says "working towards a M.S. or Ph.D." is a master's job,
    and any requirement that lists a bachelor's means the job is open to undergraduates.
    "preferred": no clear requirement, but a higher degree is preferred.
    None: open to bachelor's students, or the posting doesn't say.
    """
    accepted = degrees_mentioned(job["title"])
    for match in DEGREE_REQUIREMENT_RE.finditer(job["description"] or ""):
        accepted += degrees_mentioned(match.group(1))
    if accepted:
        lowest = min(accepted, key=DEGREE_ORDER.index)
        return None if lowest == "bachelors" else (lowest, "clear")

    preferred = []
    for match in DEGREE_PREFERRED_RE.finditer(job_text(job)):
        preferred += degrees_mentioned(match.group(1))  # "graduate degree" counts as master's
    if preferred:
        return min(preferred, key=DEGREE_ORDER.index), "preferred"
    return None


def check_degree(job, degree):
    """Exclude a job that clearly requires a higher degree than the student's.

    degree is "bachelors", "masters", "phd" or None (unknown). A "preferred" higher degree
    never excludes; it lowers the interview chance instead (see accessibility).
    """
    target = job_degree_level(job)
    if target is None or target[1] == "preferred":
        return "keep", None
    if degree is None:
        return "keep", "degree level not checked"
    if DEGREE_ORDER.index(target[0]) > DEGREE_ORDER.index(degree):
        return "exclude", None
    return "keep", None


def filter_jobs(jobs, resume, prefs):
    """List of (job, labels) for jobs without a clear conflict."""
    kept = []
    for job in jobs:
        checks = [
            check_work_auth(job, prefs.get("work_auth", "other")),
            check_graduation(job, resume.get("grad_year")),
            check_location(job, prefs.get("locations", []), prefs.get("remote_ok", True)),
            check_degree(job, resume.get("degree")),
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

    full is floored at the MEDIAN own-words score of all jobs: a posting can't earn full
    keyword marks just by being short (an empty description has a tiny own-words score,
    so any shared title word gave ratio ~1). It needs at least a typical posting's worth
    of content to count as fully covered.
    get_batch_scores(query, [i]) scores job i only, not the whole corpus per job.
    """
    docs = [tokenize(job_text(job)) for job in jobs]
    if not docs:
        return []
    bm25 = BM25Okapi(docs)
    raw = bm25.get_scores(sorted(set(tokenize(resume_query_text(resume)))))
    own = [bm25.get_batch_scores(sorted(set(doc)), [i])[0] for i, doc in enumerate(docs)]
    floor = statistics.median(own)
    scores = []
    for i in range(len(docs)):
        full = max(own[i], floor)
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
        text = embedding_text(job)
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
                                                   job_skills(job_text(job), skills))
        if is_title_only(job):
            # A title naming one skill ("Java Intern") is not the job's skill list:
            # matching it would count as 100% of the job's skills. Don't score it.
            skill = None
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
        # One row can already list several places ("SF; NYC" from Lever/Ashby).
        for location in (job["location"] or "").split("; "):
            if location and location not in groups[key]["locations"]:
                groups[key]["locations"].append(location)
    for result in groups.values():
        result["openings"] = len(result["locations"])  # used by the interview chance index
        result["locations"] = "; ".join(result["locations"])
    return list(groups.values())


# --- Interview chance index -------------------------------------------------
# interview_index = min(100, round(match score * accessibility * boost)), where boost is
# new_posting_boost for a posting under new_posting_days old, else 1. Accessibility (0-1) asks "if this
# job fits you, how likely is something to stop you getting an interview?", using the
# posting, the resume and how hard the company is to get into (config.toml [selectivity]).
# It is an estimate, not a probability: we have no interview outcomes to fit it to, so the
# weights in config.toml [interview] are judgment calls.

# A short heading line that starts the nice-to-have part of a posting ("Preferred
# qualifications", "Bonus Points", "NICE TO HAVES:"), or a line that opens with such a label
# ("Bonus points: Experience in ..."). Inline wording like "Python preferred" doesn't count,
# and "preferred" must start the line, so a bullet like "- Python experience preferred"
# is a requirement, not a heading.
PREFERRED_HEADING_RE = re.compile(
    r"^\W*(?:preferred|(?:\w+ ){0,2}(?:nice[- ]to[- ]haves?|bonus|pluses))\b[^\n]{0,30}$"
    r"|^\W*(?:preferred|nice[- ]to[- ]haves?|bonus)\b[\w ]{0,20}:", re.I | re.M)


def required_text(job):
    """Title + the description up to the first "preferred / nice to have" heading.
    With no such heading we can't tell what is optional, so everything counts as required."""
    text = job_text(job)
    match = PREFERRED_HEADING_RE.search(text)
    return text[:match.start()] if match else text


def degree_signal(job, degree, config):
    """1.0, or the penalty when the job prefers a higher degree than the student's.
    (A clear higher requirement was already filtered out; an unknown degree isn't penalised.)"""
    target = job_degree_level(job)
    if (target and target[1] == "preferred" and degree
            and DEGREE_ORDER.index(target[0]) > DEGREE_ORDER.index(degree)):
        return config["degree_preferred_penalty"]
    return 1.0


def grad_fit_signal(job, grad_year, config):
    """1.0 when the job names graduation years and the student's is one of them."""
    years = grad_year_range(job)
    if years is None or grad_year is None:
        return config["grad_unstated"]
    low, high = years
    return 1.0 if low <= grad_year <= high else 0.0


def required_skills_signal(job, resume_skills, skills):
    """(share of the job's REQUIRED skills the resume has, missing required skill names).
    1.0 if the required part names no skills we know."""
    required = job_skills(required_text(job), skills)
    have = {s.lower() for s in resume_skills}
    missing = [s for s in required if s not in have]
    return (1 - len(missing) / len(required) if required else 1.0), missing


def posting_age_days(posted_at, now):
    """Days since the posting went up, or None if the date is missing or unreadable."""
    try:
        posted = datetime.fromisoformat(posted_at)
    except (TypeError, ValueError):
        return None
    if posted.tzinfo is None:
        posted = posted.replace(tzinfo=timezone.utc)
    return (now - posted).total_seconds() / 86400


def freshness_signal(posted_at, config, now):
    """1.0 for a new posting, falling linearly to stale_floor as it ages."""
    age_days = posting_age_days(posted_at, now)
    if age_days is None:
        return config["freshness_unknown"]
    fresh, stale, floor = config["fresh_days"], config["stale_days"], config["stale_floor"]
    if age_days <= fresh:
        return 1.0
    if age_days >= stale:
        return floor
    return 1.0 - (1.0 - floor) * (age_days - fresh) / (stale - fresh)


def is_new_posting(posted_at, config, now):
    """True when the posting is less than new_posting_days old. An unknown date is not
    new; a date in the future (clock differences) counts as age 0, so it is new."""
    age_days = posting_age_days(posted_at, now)
    return age_days is not None and age_days < config["new_posting_days"]


def openings_signal(openings, config):
    """openings_single for one location, 1.0 at openings_full or more, linear between."""
    low, full = config["openings_single"], config["openings_full"]
    if openings >= full:
        return 1.0
    return low + (1.0 - low) * (max(openings, 1) - 1) / (full - 1)


# The tier names allowed in config.toml [selectivity.companies].
COMPANY_TIERS = ("very_hard", "hard", "moderate")


def normalize_company(name):
    """Lower-case letters and digits only, so "CVS Health", "cvs health" and "CVS-Health"
    are the same company."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def company_tiers(selectivity):
    """{normalised company name: tier} from [selectivity.companies].

    Every entry is checked, not just the one being looked up, so a typo such as
    "very hard" stops the app with a clear error instead of quietly counting as unlisted.
    """
    tiers = {}
    for name, tier in selectivity.get("companies", {}).items():
        if tier not in COMPANY_TIERS:
            raise ValueError(f'config.toml [selectivity.companies]: "{name}" has tier '
                             f'"{tier}"; use one of {", ".join(COMPANY_TIERS)}')
        tiers[normalize_company(name)] = tier
    return tiers


def company_signal(company, config):
    """(value, tier or None, sourced) for how hard the company is to get an interview at.

    The tiers are the owner's judgment. "sourced" is True only when [selectivity.sources]
    names a published figure behind the rating. A company that isn't listed gets
    `unlisted`, which is set slightly easier than any listed tier on purpose.
    """
    selectivity = config["selectivity"]
    key = normalize_company(company)
    tier = company_tiers(selectivity).get(key)
    if tier is None:
        return selectivity["unlisted"], None, False
    sources = {normalize_company(name) for name in selectivity.get("sources", {})}
    return selectivity[tier], tier, key in sources


def company_basis(company, config):
    """Short text saying what a company's rating is based on, e.g. "intern pay ~$62/hr,
    7 data points", from [selectivity.basis]; None if the config gives no basis.

    Shown next to the rating so a reader can tell a pay-based rating from a hand-made one.
    """
    basis = {normalize_company(name): text
             for name, text in config["selectivity"].get("basis", {}).items()}
    return basis.get(normalize_company(company))


def accessibility(result, resume, config, skills, now=None):
    """(accessibility 0-1, missing required skills) for one ranked result.

    A weighted average of the six signals above, weights from config.toml [interview]
    (five for title-only jobs, which have no requirements to check).
    `now` can be passed in so tests don't depend on today's date.
    """
    settings = config["interview"]
    now = now or datetime.now(timezone.utc)
    job = result["job"]
    signals = {
        "company": company_signal(job["company"], config)[0],
        "degree": degree_signal(job, resume.get("degree"), settings),
        "grad_fit": grad_fit_signal(job, resume.get("grad_year"), settings),
        "freshness": freshness_signal(job["posted_at"], settings, now),
        "openings": openings_signal(result.get("openings", 1), settings),
    }
    missing_required = []
    if not is_title_only(job):
        # A title-only job has no requirements text. Scoring 1.0 ("names no skills you
        # lack") would favour it for missing text, so the signal is left out and the
        # weighted average uses the other five.
        signals["required_skills"], missing_required = required_skills_signal(
            job, resume.get("skills", []), skills)
    total = sum(settings[name] * value for name, value in signals.items())
    return total / sum(settings[name] for name in signals), missing_required


def rank(resume, prefs, conn, config, skills, top_n=20, method="combined", sort_by="match",
         now=None):
    """The whole pipeline: score all open jobs -> filter -> sort -> group same postings ->
    interview chance index -> (re-sort by it if sort_by == "interview") -> top_n.

    Scoring comes BEFORE filtering on purpose: BM25's word statistics (how rare a word
    is) are computed over the jobs it is given, so scoring every open job means a job's
    score never changes with the location or work-authorization settings.
    The interview index comes after grouping, so "openings" sees every city of a posting.
    top_n=None returns every job that passed the filters (list[:None] is the whole list).
    """
    company_tiers(config["selectivity"])  # fail on a config typo even if no job is affected
    jobs = open_jobs(conn)
    results = score_jobs(resume, jobs, conn, config, skills)
    labels = {job["id"]: job_labels for job, job_labels in filter_jobs(jobs, resume, prefs)}
    kept = [{**r, "labels": ([TITLE_ONLY_LABEL] if is_title_only(r["job"]) else [])
                            + labels[r["job"]["id"]]}
            for r in results if r["job"]["id"] in labels]
    grouped = group_duplicates(sort_results(kept, method))
    settings = config["interview"]
    now = now or datetime.now(timezone.utc)
    for result in grouped:
        access, missing_required = accessibility(result, resume, config, skills, now)
        result["is_new"] = is_new_posting(result["job"]["posted_at"], settings, now)
        boost = settings["new_posting_boost"] if result["is_new"] else 1.0
        result["accessibility"] = access
        result["interview_index"] = min(100, round(result["score"] * access * boost))
        result["missing_required"] = missing_required
        # For the results page: "company difficulty: very hard (sourced)".
        _, result["company_tier"], result["company_tier_sourced"] = company_signal(
            result["job"]["company"], config)
        result["company_tier_basis"] = company_basis(result["job"]["company"], config)
    if sort_by == "interview":
        # sorted() is stable, so equal indexes stay in best-match order.
        grouped = sorted(grouped, key=lambda r: r["interview_index"], reverse=True)
    return grouped[:top_n]
