"""Lever Postings API: GET api.lever.co/v0/postings/{company}?mode=json

Response: a JSON list of postings: [{id, text (title), hostedUrl, applyUrl, createdAt (ms),
           categories: {commitment, location, allLocations, team}, workplaceType,
           descriptionPlain, lists: [{text, content (HTML)}], additionalPlain, ...}]
"""

from datetime import datetime, timezone

from sources import get_json, html_to_text

URL = "https://api.lever.co/v0/postings/{company}?mode=json"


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
        "is_intern_hint": (categories.get("commitment") or "").lower() == "internship",
    }


def fetch(company):
    return [normalize(job, company) for job in get_json(URL.format(company=company))]
