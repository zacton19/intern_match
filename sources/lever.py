"""Lever Postings API: GET api.lever.co/v0/postings/{company}?mode=json
EU boards (links on jobs.eu.lever.co) use the same API on another host:
                      GET api.eu.lever.co/v0/postings/{company}?mode=json

Response: a JSON list of postings: [{id, text (title), hostedUrl, applyUrl, createdAt (ms),
           categories: {commitment, location, allLocations, team}, workplaceType,
           descriptionPlain, lists: [{text, content (HTML)}], additionalPlain, ...}]
"""

import re
from datetime import datetime, timezone

from sources import get_json, html_to_text

URL = "https://api.lever.co/v0/postings/{company}?mode=json"
EU_URL = "https://api.eu.lever.co/v0/postings/{company}?mode=json"


# Boards spell the commitment freely ("Internship", "Intern/Co-op", "Summer Intern"), so any
# value naming intern(ship) or co-op counts. \b keeps "International" from matching.
INTERN_COMMITMENT_RE = re.compile(r"\b(intern|interns|internships?|co-?op)\b", re.I)


def is_intern_commitment(commitment):
    return bool(INTERN_COMMITMENT_RE.search(commitment or ""))


def normalize(raw, company):
    categories = raw.get("categories") or {}
    locations = categories.get("allLocations") or [categories.get("location") or ""]
    # The requirements live in "lists" (e.g. "What we're looking for"), so include them.
    sections = [raw.get("descriptionPlain") or ""]
    for item in raw.get("lists") or []:
        sections.append(item.get("text", "") + "\n" + html_to_text(item.get("content")))
    sections.append(raw.get("additionalPlain") or "")
    created = raw.get("createdAt")
    return {
        "source": "lever",
        "company": company.capitalize(),  # the API has no company name, only the board slug
        "external_id": raw["id"],
        "title": raw["text"].strip(),
        "location": "; ".join(loc for loc in locations if loc),
        "remote": raw.get("workplaceType") == "remote",
        "description": "\n".join(s for s in sections if s).strip(),
        "apply_url": raw.get("applyUrl") or raw["hostedUrl"],
        "posted_at": datetime.fromtimestamp(created / 1000, timezone.utc).isoformat() if created else None,
        "is_intern_hint": is_intern_commitment(categories.get("commitment")),
    }


def fetch(company):
    return [normalize(job, company) for job in get_json(URL.format(company=company))]


def fetch_eu(company):
    """EU boards are a separate source, "lever_eu", so job ids ("lever_eu:slug:id") and
    closing old jobs never mix them up with a US board that has the same slug."""
    jobs = [normalize(job, company) for job in get_json(EU_URL.format(company=company))]
    for job in jobs:
        job["source"] = "lever_eu"
    return jobs
