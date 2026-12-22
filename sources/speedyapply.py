"""The public SpeedyApply internship list (a GitHub README):
  https://raw.githubusercontent.com/speedyapply/2027-SWE-College-Jobs/main/README.md
Credit: the SpeedyApply project (github.com/speedyapply) maintains the list.

Each section ("FAANG+", "Quant", "Other") is a Markdown table between <!-- TABLE_START -->
and <!-- TABLE_END --> (checked December 2026):
  | Company | Position | Location | Posting | Age |
  | <a href="site"><strong>Name</strong></a> | Software Intern | San Diego, CA | <a href="apply link"><img alt="Apply"></a> | 3d |

The list is used two ways:
  1. discover.py maps apply links that point at a board with a public API (Greenhouse,
     Lever, Ashby, Workable, SmartRecruiters) to (source, slug); ingest.py then fetches
     those jobs, with full descriptions, from the API.
  2. title_only_jobs() below turns every OTHER row (Workday, iCIMS, company sites, ...) into a
     "title only" job: just what the table says. We never open those apply links, so
     these jobs have no description and their score is rough.
"""

import hashlib
import html
import re
from datetime import timedelta
from urllib.parse import parse_qs, urlparse

# Hosts whose first path part is the company's board slug, e.g.
# https://job-boards.greenhouse.io/{slug}/jobs/123 or https://jobs.lever.co/{slug}/abc-123.
BOARD_HOSTS = {
    "job-boards.greenhouse.io": "greenhouse",
    "boards.greenhouse.io": "greenhouse",
    "jobs.lever.co": "lever",
    "jobs.eu.lever.co": "lever_eu",
    "jobs.ashbyhq.com": "ashby",
    "apply.workable.com": "workable",
    "jobs.smartrecruiters.com": "smartrecruiters",
}
HREF_RE = re.compile(r'href="([^"]+)"')
# "3d", "12h", "2w", "1mo": the table's Age column. Unknown formats give no date.
AGE_RE = re.compile(r"^(\d+)\s*(h|d|w|mo)$")
AGE_UNITS = {"h": timedelta(hours=1), "d": timedelta(days=1), "w": timedelta(weeks=1),
             "mo": timedelta(days=30)}


def cell_text(cell):
    """'<a href="x"><strong>Acme &amp; Co</strong></a>' -> 'Acme & Co'"""
    return html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()


def parse_rows(markdown, section):
    """One dict {company, title, location, apply_url, age} per row under "### {section}".

    We take the first table after the heading, so other sections are never read.
    Raises ValueError if the heading or the table markers are gone: better to fail loudly
    than to quietly close every listing.
    """
    lines = markdown.splitlines()
    start = lines.index(f"### {section}")
    table_start = lines.index("<!-- TABLE_START -->", start)
    table_end = lines.index("<!-- TABLE_END -->", table_start)
    rows = []
    for line in lines[table_start + 1:table_end]:
        cells = line.strip().strip("|").split("|")
        if len(cells) < 4 or cells[0].strip() in ("Company", "---"):
            continue  # header and separator rows
        link = HREF_RE.search(cells[3])
        if cell_text(cells[0]) and link:
            rows.append({"company": cell_text(cells[0]), "title": cell_text(cells[1]),
                         "location": cell_text(cells[2]),
                         "apply_url": html.unescape(link.group(1)),
                         "age": cells[4].strip() if len(cells) > 4 else ""})
    return rows


def slug_from_url(url):
    """Return (source, slug) for an apply link on a board with a public API, or None."""
    parsed = urlparse(url)
    source = BOARD_HOSTS.get(parsed.netloc.lower())
    if not source:
        return None  # Workday, iCIMS, company sites, ... have no public API we use
    parts = [part for part in parsed.path.split("/") if part]
    if source == "greenhouse" and parts[:1] == ["embed"]:
        # Embedded form: boards.greenhouse.io/embed/job_app?for={slug}&token=123
        slug = parse_qs(parsed.query).get("for", [""])[0]
    else:
        slug = parts[0] if parts else ""
    return (source, slug) if slug else None


def job_id_from_url(url):
    """The id ingest.py gives the API job behind an apply link, "source:slug:external_id",
    or None if the link has no recognisable job id. Used to mark jobs that are on the list.

      greenhouse       /{slug}/jobs/{id}, ?gh_jid={id} or /embed/job_app?for={slug}&token={id}
      lever, lever_eu  /{slug}/{uuid}[/apply]
      ashby            /{slug}/{uuid}[/application]
      workable         /{slug}/j/{shortcode}
      smartrecruiters  /{company}/{id}-job-title
    """
    board = slug_from_url(url)
    if not board:
        return None
    source, slug = board
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]
    query = parse_qs(parsed.query)
    external_id = None
    if source == "greenhouse":
        if "jobs" in parts[:-1]:
            external_id = parts[parts.index("jobs") + 1]
        else:
            external_id = (query.get("token") or query.get("gh_jid") or [None])[0]
    elif source in ("lever", "lever_eu", "ashby") and len(parts) > 1:
        external_id = parts[1]
    elif source == "workable" and len(parts) > 2 and parts[1] == "j":
        external_id = parts[2]
    elif source == "smartrecruiters" and len(parts) > 1:
        external_id = parts[1].split("-")[0]
    return f"{source}:{slug}:{external_id}" if external_id else None


def posted_at_from_age(age, now):
    """ISO date for a table Age like "3d" (now minus 3 days), or None if unreadable."""
    match = AGE_RE.match(age.strip().lower())
    if not match:
        return None
    return (now - int(match.group(1)) * AGE_UNITS[match.group(2)]).isoformat()


def title_only_job(row, now):
    """A normalized job dict built only from the table row (no description)."""
    return {
        "source": "speedyapply",
        # A short hash of the link: stable between runs and unique per listing.
        "external_id": hashlib.sha256(row["apply_url"].encode("utf-8")).hexdigest()[:12],
        "company": row["company"],
        "title": row["title"],
        "location": row["location"],
        "remote": "remote" in row["location"].lower(),
        "description": "",
        "apply_url": row["apply_url"],
        "posted_at": posted_at_from_age(row["age"], now),
        "is_intern_hint": True,  # every row of the list is an internship
        "title_only": True,
    }


def title_only_jobs(rows, covered_boards, now):
    """Title-only jobs for the rows (from parse_rows) whose board was NOT fetched via an API.

    covered_boards: {(source, slug.lower())} for boards ingest.py fetched successfully
    this run. A row on such a board is skipped (its API job has the full data); a row on
    a board with an API that we could not fetch still comes in as title-only.
    """
    jobs = []
    for row in rows:
        board = slug_from_url(row["apply_url"])
        if board and (board[0], board[1].lower()) in covered_boards:
            continue
        jobs.append(title_only_job(row, now))
    return jobs
