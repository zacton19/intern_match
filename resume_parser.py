"""Turn a resume PDF into structured fields: skills, graduation date, degree, experience, projects.

Everything happens in memory: the PDF bytes come in, a dict comes out, nothing is saved.
The parser is rule-based (regexes + a skills list) so every result can be explained;
the review page lets the student fix whatever it gets wrong.
"""

import re
import tomllib
from pathlib import Path

import pymupdf

# --- Text -------------------------------------------------------------------


def extract_text(pdf_bytes):
    """All text of the PDF, page by page, read straight from memory (never written to disk)."""
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


# --- Skills -----------------------------------------------------------------

# A skill must not be glued to other "word" characters. \b is not enough because
# "C++", "C#" and ".NET" start or end with symbols, so we spell out the boundaries:
#   before: no letter/digit/_/+/#/.   (so "js" in "Node.js" and "net" in "ASP.NET" don't count)
#   after:  no letter/digit/_/+/#     (so "C" in "C++" and "java" in "javascript" don't count)
BEFORE = r"(?<![\w+#.])"
AFTER = r"(?![\w+#])"

# Ambiguous short names ("Go", "R", "C") must sit in a list, like "Languages: Python, Go, C":
# preceded by a separator or the start of a line, and followed by one or the end of a line.
# This rejects "Go to market", "R&D", "R. Smith", "C-suite" and "Grade C in physics".
LIST_BEFORE = r"(?:^|(?<=[,:;/(|•])|(?<=[,:;/(|•]\s))"
LIST_AFTER = r"(?=\s*(?:[,;/)|•]|$))"


def term_pattern(term):
    """Regex source for one skill name; a space matches any whitespace (PDF lines wrap)."""
    return re.escape(term).replace(r"\ ", r"\s+")


# Next to this file, so the parser works whatever the current working directory is.
SKILLS_PATH = Path(__file__).parent / "skills.toml"


def load_skills(path=SKILLS_PATH):
    """Read skills.toml and compile one regex per skill, once, so matching many jobs is fast.

    Returns a list of (canonical_name, compiled_regex). A canonical name can appear twice:
    once for its case-insensitive names and once for its exact-case short form ("Go").
    """
    with open(path, "rb") as f:
        config = tomllib.load(f)

    skills = []
    for canonical, synonyms in config["skills"].items():
        names = list(synonyms)
        if canonical not in config.get("case_sensitive", {}):
            names.append(canonical)  # ambiguous names are handled below instead
        if names:
            names.sort(key=len, reverse=True)  # try "react native" before "react"
            alternatives = "|".join(term_pattern(name) for name in names)
            skills.append((canonical, re.compile(f"{BEFORE}(?:{alternatives}){AFTER}", re.I)))

    for canonical, exact in config.get("case_sensitive", {}).items():
        pattern = f"{LIST_BEFORE}{term_pattern(exact)}{LIST_AFTER}"
        skills.append((canonical, re.compile(pattern, re.M)))  # no re.I: case matters
    return skills


def extract_skills(text, skills):
    """Sorted canonical names of every skill mentioned in the text."""
    return sorted({canonical for canonical, pattern in skills if pattern.search(text)})


# --- Sections ---------------------------------------------------------------

# Heading text (lower case, no trailing colon) -> section key. Headings we don't
# use still matter: they mark where the previous section ends.
HEADINGS = {
    "education": "education",
    "academic background": "education",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "relevant experience": "experience",
    "employment": "experience",
    "employment history": "experience",
    "work history": "experience",
    "internships": "experience",
    "projects": "projects",
    "personal projects": "projects",
    "academic projects": "projects",
    "technical projects": "projects",
    "selected projects": "projects",
    "skills": "skills",
    "technical skills": "skills",
    "skills and interests": "skills",
    "skills & interests": "skills",
    "technologies": "skills",
    "summary": "other",
    "objective": "other",
    "awards": "other",
    "honors": "other",
    "honors and awards": "other",
    "honors & awards": "other",
    "certifications": "other",
    "leadership": "other",
    "activities": "other",
    "extracurricular activities": "other",
    "leadership and activities": "other",
    "leadership & activities": "other",
    "volunteer experience": "other",
    "publications": "other",
    "interests": "other",
    "relevant coursework": "other",
    "coursework": "other",
}


def heading_key(line):
    """The section a line starts, or None if it is an ordinary line."""
    name = re.sub(r"\s+", " ", line).strip().rstrip(":").lower()
    return HEADINGS.get(name)


def split_sections(text):
    """Group lines under the heading above them.

    Returns {"education", "experience", "projects", "skills"} -> text ("" if missing).
    Lines before the first heading (name, contact info) and "other" sections are dropped.
    """
    sections = {"education": [], "experience": [], "projects": [], "skills": []}
    current = None
    for line in text.splitlines():
        key = heading_key(line)
        if key:
            current = key if key in sections else None
        elif current:
            sections[current].append(line)
    return {key: "\n".join(lines).strip() for key, lines in sections.items()}


# --- Graduation date --------------------------------------------------------

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
# Graduations happen at the end of a term, so a season means the month the term ends.
SEASONS = {"spring": 5, "summer": 8, "fall": 12, "autumn": 12, "winter": 12}

MONTH_WORD = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"spring|summer|fall|autumn|winter"
)
# One date: "May 2027", "Spring 2028", "05/2027" or just "2027".
DATE = rf"(?:\b(?P<word>{MONTH_WORD})\b\.?,?\s+|\b(?P<num>\d{{1,2}})/)?(?P<year>(?:19|20)\d{{2}})\b"
DATE_RE = re.compile(DATE, re.I)
# A date shortly after a graduation keyword, e.g. "Expected May 2027", "Class of 2027".
KEYWORD_DATE_RE = re.compile(
    rf"\b(?:expected|anticipated|graduat\w*|class of)\b[^\n\d]{{0,40}}?{DATE}", re.I
)


def to_year_month(match):
    """(year, month or None) from a DATE match."""
    year = int(match["year"])
    if match["word"]:
        word = match["word"].lower()
        return year, SEASONS.get(word) or MONTHS[word[:3]]
    if match["num"] and 1 <= int(match["num"]) <= 12:
        return year, int(match["num"])
    return year, None


def extract_graduation(text):
    """The (year, month or None) the student graduates, or None if we can't tell.

    1. A date next to a graduation keyword in the Education section ("Expected May 2027").
    2. Otherwise the latest date in the Education section: in "2024 – 2027"
       or "Aug 2023 – May 2027" the end date is the graduation.
    3. Only then a keyword date anywhere else, so "Graduate Teaching Assistant, 2025"
       in Experience can't beat the Education section.
    """
    education = split_sections(text)["education"]
    match = KEYWORD_DATE_RE.search(education)
    if match:
        return to_year_month(match)

    dates = [to_year_month(m) for m in DATE_RE.finditer(education)]
    if dates:
        return max(dates, key=lambda d: (d[0], d[1] or 0))

    match = KEYWORD_DATE_RE.search(text)
    return to_year_month(match) if match else None


# --- Degree level -----------------------------------------------------------

# How to spot each degree. matching.py reuses these to read job requirements.
# Plain "MS"/"BS" only count before "in"/"of" ("BS in Computer Science"), and "M.A." needs
# its dots, so "MS Excel" or a "Boston, MA" address isn't read as a degree.
DEGREE_PATTERNS = {
    "phd": re.compile(r"\bph\.?\s?d\b|\bdoctor(?:ate|al| of)\b", re.I),
    "masters": re.compile(r"\bmaster(?:['’]?s\b| of\b)|\bm\.\s?(?:s|sc|a|eng)\.|\bm\.?sc\b"
                          r"|\bmeng\b|\bms (?:in|of)\b|\bgraduate degree", re.I),
    "bachelors": re.compile(r"\bbachelor|\bb\.\s?(?:s|sc|a|eng)\.|\bb\.?sc\b|\bbs (?:in|of)\b"
                            r"|\bundergrad", re.I),
}
# Lowest to highest, so a degree can be compared with DEGREE_ORDER.index(...).
DEGREE_ORDER = ["bachelors", "masters", "phd"]


def degrees_mentioned(text):
    """Every degree level named in the text, lowest first, e.g. ["bachelors", "masters"]."""
    return [level for level in DEGREE_ORDER if DEGREE_PATTERNS[level].search(text)]


def extract_degree(text):
    """The highest degree named in the Education section ("bachelors", "masters", "phd"),
    in progress or completed, or None if we can't tell. Only the Education section counts,
    so "worked with PhD researchers" under Experience doesn't make anyone a PhD student."""
    degrees = degrees_mentioned(split_sections(text)["education"])
    return degrees[-1] if degrees else None


# --- Everything together ----------------------------------------------------


def parse_resume(pdf_bytes, skills):
    """Parse a resume PDF into the fields shown on the review page."""
    text = extract_text(pdf_bytes)
    sections = split_sections(text)
    graduation = extract_graduation(text) or (None, None)
    return {
        "text": text,
        "skills": extract_skills(text, skills),
        "grad_year": graduation[0],
        "grad_month": graduation[1],
        "degree": extract_degree(text),
        "experience": sections["experience"],
        "projects": sections["projects"],
    }
