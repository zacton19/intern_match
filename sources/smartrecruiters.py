"""SmartRecruiters Posting API (public, no key):
  list:    GET api.smartrecruiters.com/v1/companies/{company}/postings?limit=100&offset=N
  details: GET api.smartrecruiters.com/v1/companies/{company}/postings/{id}

List response: {"offset", "limit", "totalFound", "content": [{id, name (title), uuid,
                company: {identifier, name}, releasedDate, location: {city, region, country,
                remote, hybrid, fullLocation}, typeOfEmployment: {id ("intern", "permanent",
                ...), label}, experienceLevel: {id ("internship", ...)}, ref, ...}]}
Details add: postingUrl, applyUrl, active, and jobAd: {"sections": {companyDescription,
             jobDescription, qualifications, additionalInformation: {title, text (HTML)}}}.

The list has no descriptions, and big employers have thousands of postings (Bosch Group:
~5000), so the per-posting details request is made only for postings that pass the
caller's `wanted` check (ingest.py passes its CS-internship title filter).
"""

from sources import get_json, html_to_text

LIST_URL = "https://api.smartrecruiters.com/v1/companies/{company}/postings?limit=100&offset={offset}"
DETAIL_URL = "https://api.smartrecruiters.com/v1/companies/{company}/postings/{id}"


def location_text(location):
    return location.get("fullLocation") or ", ".join(
        part for part in (location.get("city"), location.get("region"),
                          (location.get("country") or "").upper()) if part)


def normalize(raw, company):
    """A job from a list entry; description and apply_url are filled in by add_details."""
    location = raw.get("location") or {}
    return {
        "source": "smartrecruiters",
        "company": (raw.get("company") or {}).get("name") or company,
        "external_id": str(raw["id"]),
        "title": raw["name"].strip(),
        "location": location_text(location),
        "remote": bool(location.get("remote")),
        "description": "",
        "apply_url": f"https://jobs.smartrecruiters.com/{company}/{raw['id']}",
        "posted_at": raw.get("releasedDate"),
        "is_intern_hint": (raw.get("typeOfEmployment") or {}).get("id") == "intern"
                          or (raw.get("experienceLevel") or {}).get("id") == "internship",
    }


def add_details(job, company):
    """Fill in the description (all jobAd sections, in order) and the real apply link."""
    details = get_json(DETAIL_URL.format(company=company, id=job["external_id"]))
    sections = (details.get("jobAd") or {}).get("sections") or {}
    parts = [section.get("title", "") + "\n" + html_to_text(section.get("text"))
             for section in sections.values() if section.get("text")]
    job["description"] = "\n".join(parts).strip()
    job["apply_url"] = details.get("postingUrl") or job["apply_url"]
    return job


def fetch(company, wanted=lambda job: True):
    jobs, offset = [], 0
    while True:
        page = get_json(LIST_URL.format(company=company, offset=offset))
        jobs += [normalize(raw, company) for raw in page["content"]]
        offset += len(page["content"])
        if not page["content"] or offset >= page["totalFound"]:
            break
    return [add_details(job, company) for job in jobs if wanted(job)]
