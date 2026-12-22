"""Workable job widget API: GET apply.workable.com/api/v1/widget/accounts/{company}?details=true

This is the public endpoint Workable offers for embedding a company's job list on its own
website. (Checked December 2026: the older www.workable.com/api/accounts/{slug} address now
redirects, and the careers page's POST /api/v3/.../jobs has no descriptions.)

Response: {"name": company name, "description": HTML, "jobs": [{title, shortcode,
           employment_type, telecommuting, url, application_url, published_on (YYYY-MM-DD),
           created_at, country, city, state, education, experience ("Internship", ...),
           function, industry, locations: [{country, countryCode, city, region, hidden}],
           description (HTML)}]}
A job open in several places appears once PER LOCATION with the same shortcode, so we merge
those rows into one job.
"""

from sources import get_json, html_to_text

URL = "https://apply.workable.com/api/v1/widget/accounts/{company}?details=true"


def location_text(raw):
    """"Laramie, Wyoming, United States" from the city/state/country fields."""
    return ", ".join(part for part in (raw.get("city"), raw.get("state"), raw.get("country"))
                     if part)


def normalize(raw, company_name):
    return {
        "source": "workable",
        "company": company_name,
        "external_id": raw["shortcode"],
        "title": raw["title"].strip(),
        "location": location_text(raw),
        "remote": bool(raw.get("telecommuting")),
        "description": html_to_text(raw.get("description")),
        "apply_url": raw.get("application_url") or raw["url"],
        "posted_at": raw.get("published_on") or raw.get("created_at"),
        "is_intern_hint": raw.get("experience") == "Internship",
    }


def fetch(company):
    data = get_json(URL.format(company=company))
    name = data.get("name") or company
    jobs = {}  # shortcode -> job; one row per location, so merge the locations
    for raw in data["jobs"]:
        job = normalize(raw, name)
        if job["external_id"] not in jobs:
            jobs[job["external_id"]] = job
            continue
        kept = jobs[job["external_id"]]
        if job["location"] and job["location"] not in kept["location"].split("; "):
            kept["location"] = "; ".join(filter(None, [kept["location"], job["location"]]))
    return list(jobs.values())
