"""Ashby Job Posting API: GET api.ashbyhq.com/posting-api/job-board/{company}

Response: {"apiVersion": "1", "jobs": [{id, title, location, secondaryLocations, employmentType
           (FullTime | Intern | ...), isRemote, workplaceType, isListed, publishedAt,
           jobUrl, applyUrl, descriptionPlain, ...}]}
"""

from sources import get_json

URL = "https://api.ashbyhq.com/posting-api/job-board/{company}"


def normalize(raw, company):
    locations = [raw.get("location") or ""]
    locations += [loc.get("location", "") for loc in raw.get("secondaryLocations") or []]
    return {
        "source": "ashby",
        "company": company.capitalize(),  # the API has no company name, only the board slug
        "external_id": raw["id"],
        "title": raw["title"].strip(),
        "location": "; ".join(loc for loc in locations if loc),
        "remote": bool(raw.get("isRemote")) or raw.get("workplaceType") == "Remote",
        "description": (raw.get("descriptionPlain") or "").strip(),
        "apply_url": raw.get("applyUrl") or raw["jobUrl"],
        "posted_at": raw.get("publishedAt"),
        "is_intern_hint": raw.get("employmentType") == "Intern",
    }


def fetch(company):
    data = get_json(URL.format(company=company))
    return [normalize(job, company) for job in data["jobs"] if job.get("isListed", True)]
