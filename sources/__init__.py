"""One module per job board. Each exposes fetch(company) -> list of normalized job dicts.

A normalized job dict has these keys:
    source, company, external_id, title, location, remote (bool),
    description (plain text), apply_url, posted_at (ISO string or None),
    is_intern_hint (bool: the board itself labels the job as an internship)
and optionally title_only (bool, default False): sources/speedyapply.py sets it for jobs
built from the SpeedyApply table alone, which have no description.
"""

import html
import json
import re
import urllib.request

USER_AGENT = "intern-match/1.0 (portfolio project)"


def get_json(url, timeout=30):
    """GET a URL and parse the JSON body."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def get_text(url, timeout=30):
    """GET a URL and return the body as text (used by discover.py for a Markdown file)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8")


def html_to_text(raw):
    """Turn an HTML job description into plain text."""
    if not raw:
        return ""
    text = html.unescape(raw)  # Greenhouse sends entity-escaped HTML
    text = re.sub(r"<(br|/p|/li|/h\d|/div)[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()
