"""Greenhouse Job Board API: GET boards-api.greenhouse.io/v1/boards/{company}/jobs?content=true

Response: {"jobs": [{id, title, absolute_url, location: {name}, content (escaped HTML),
            first_published, updated_at, company_name, ...}], "meta": {...}}
"""

from sources import get_json, html_to_text

URL = "https://boards-api.greenhouse.io/v1/boards/{company}/jobs?content=true"


def normalize(raw, company):
    location = (raw.get("location") or {}).get("name") or ""
    return {
        "source": "greenhouse",
        "company": raw.get("company_name") or company,
        "external_id": str(raw["id"]),
        "title": raw["title"].strip(),
        "location": location,
        "remote": "remote" in location.lower(),
        "description": html_to_text(raw.get("content")),
        "apply_url": raw["absolute_url"],
        "posted_at": raw.get("first_published") or raw.get("updated_at"),
        "is_intern_hint": False,  # Greenhouse has no employment-type field
    }


def fetch(company):
    data = get_json(URL.format(company=company))
    return [normalize(job, company) for job in data["jobs"]]
