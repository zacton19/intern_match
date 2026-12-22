"""discover.py tests. The Markdown list below is synthetic (written for these tests, shaped
like the SpeedyApply README tables). get_text and verify are replaced, so nothing touches
the network, and main() writes only into pytest's tmp_path."""

import tomllib

import pytest

import discover
from discover import find_new_companies, parse_other_section, render, slug_from_url, toml_string


def row(name_html, apply_url):
    """One table row: company cell, position, location, apply link."""
    return (f'| <a href="https://example.com"><strong>{name_html}</strong></a> | SWE Intern '
            f'| NYC | <a href="{apply_url}"><img alt="Apply"></a> |')


def table(*rows):
    return ["<!-- TABLE_START -->", "| Company | Position | Location | Posting |",
            "|---|---|---|---|", *rows, "<!-- TABLE_END -->"]


MARKDOWN = "\n".join([
    "# 2027 SWE College Jobs", "",
    "### FAANG+", *table(row("BigCo", "https://jobs.lever.co/bigco/1")), "",
    "### Quant", *table(row("QuantCo", "https://jobs.ashbyhq.com/quantco/1")), "",
    "### Other",
    *table(
        row("Acme &amp; Sons", "https://job-boards.greenhouse.io/acme/jobs/1"),
        row("<em>Zed</em> Labs", "https://jobs.lever.co/zedlabs/abc-123"),
        row("Workday Inc", "https://wd.myworkdayjobs.com/en-US/x/job/1"),
    ),
])


# --- parse_other_section ----------------------------------------------------

def test_parse_reads_only_the_chosen_section():
    names = [name for name, _ in parse_other_section(MARKDOWN, "Other")]
    assert names == ["Acme & Sons", "Zed Labs", "Workday Inc"]


def test_parse_skips_header_and_separator_rows():
    rows = parse_other_section(MARKDOWN, "Other")
    assert all(name not in ("Company", "---") for name, _ in rows)
    assert rows[0][1] == "https://job-boards.greenhouse.io/acme/jobs/1"


def test_parse_missing_heading_raises():
    with pytest.raises(ValueError):
        parse_other_section(MARKDOWN, "Startups")


# --- slug_from_url ----------------------------------------------------------

@pytest.mark.parametrize("url, expected", [
    ("https://job-boards.greenhouse.io/acme/jobs/123", ("greenhouse", "acme")),
    ("https://job-boards.greenhouse.io/acme/jobs/123?gh_jid=123", ("greenhouse", "acme")),
    ("https://boards.greenhouse.io/acme/jobs/123?gh_jid=123", ("greenhouse", "acme")),
    ("https://boards.greenhouse.io/embed/job_app?for=acme&token=123", ("greenhouse", "acme")),
    ("https://jobs.lever.co/acme/0a1b2c3d-uuid", ("lever", "acme")),
    ("https://jobs.ashbyhq.com/acme/0a1b2c3d-uuid", ("ashby", "acme")),
])
def test_slug_from_board_links(url, expected):
    assert slug_from_url(url) == expected


@pytest.mark.parametrize("url", [
    "https://jobs.eu.lever.co/acme/0a1b2c3d",            # EU Lever: different API host
    "https://acme.wd5.myworkdayjobs.com/en-US/careers/job/1",
    "https://apply.workable.com/acme/j/123/",
    "not a url",
    "https://jobs.lever.co/",                           # no slug
    "https://boards.greenhouse.io/embed/job_app?token=1",  # embed without for=
])
def test_slug_from_other_links_is_none(url):
    assert slug_from_url(url) is None


# --- find_new_companies -----------------------------------------------------

def test_find_new_companies_dedupes_and_skips_configured():
    rows = [
        ("Acme", "https://jobs.lever.co/Acme/1"),
        ("Acme again", "https://jobs.lever.co/acme/2"),   # same board, other case
        ("Known", "https://jobs.ashbyhq.com/KNOWN/1"),    # already in config
        ("Workday", "https://x.myworkdayjobs.com/a/1"),    # not a board link
    ]
    new, skipped = find_new_companies(rows, {"ashby": ["known"], "lever": []})
    assert new == {("lever", "Acme"): "Acme"}
    assert skipped == 1


# --- render / toml_string ---------------------------------------------------

def test_toml_string_round_trips_quotes_and_backslashes():
    name = 'Say "hi" \\ bye'
    assert tomllib.loads(f"x = {toml_string(name)}")["x"] == name


def test_render_parses_with_sorted_lists_and_names_only_for_lever_ashby():
    companies = {("greenhouse", "zeta"): "Zeta", ("greenhouse", "Alpha"): "Alpha",
                 ("lever", "b-co"): 'B "Quoted" Co', ("ashby", "a-co"): "A\\Co"}
    data = tomllib.loads(render(companies, "https://example.com/list.md", "Other"))
    assert data["companies"] == {"greenhouse": ["Alpha", "zeta"], "lever": ["b-co"],
                                 "ashby": ["a-co"]}
    assert data["company_names"] == {"b-co": 'B "Quoted" Co', "a-co": "A\\Co"}


# --- main -------------------------------------------------------------------

def test_main_writes_only_verified_boards_to_given_path(tmp_path, monkeypatch, capsys):
    (tmp_path / "config.toml").write_text(
        '[discovery]\nurl = "https://example.com/list.md"\nsection = "Other"\n'
        '[companies]\ngreenhouse = []\nlever = []\nashby = []\n', encoding="utf-8")
    output = tmp_path / "discovered_companies.toml"
    monkeypatch.setattr(discover, "ROOT", tmp_path)
    monkeypatch.setattr(discover, "OUTPUT", output)
    monkeypatch.setattr(discover, "get_text", lambda url: MARKDOWN)
    monkeypatch.setattr(discover, "verify",
                        lambda source, slug: "HTTP 404" if slug == "zedlabs" else None)

    discover.main()

    data = tomllib.loads(output.read_text(encoding="utf-8"))
    assert data["companies"] == {"greenhouse": ["acme"], "lever": [], "ashby": []}
    assert data["company_names"] == {}
    out = capsys.readouterr().out
    assert "FAILED" in out and "zedlabs" in out
    assert "Verified:                              1" in out
    assert "Failed:                                1" in out
