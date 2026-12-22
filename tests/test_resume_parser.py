"""Resume parser tests. The resume text is synthetic (written for these tests) and the
PDF is generated in memory with pymupdf, so no real resume is ever committed."""

import pymupdf
import pytest

from resume_parser import (
    extract_graduation,
    extract_skills,
    extract_text,
    load_skills,
    parse_resume,
    split_sections,
)

RESUME_TEXT = """Jane Doe
jane@example.com | github.com/janedoe
EDUCATION
B.S. Computer Science, State University
Expected May 2027
EXPERIENCE
Software Intern, Acme Corp
Built REST APIs in Python and PostgreSQL
PROJECTS
Chess Engine - wrote a move generator in C++
SKILLS
Languages: Python, Java, C++, SQL
Tools: Docker, k8s
"""


@pytest.fixture(scope="module")
def skills():
    """Compile the skill regexes once for the whole module."""
    return load_skills()


def make_pdf(text):
    """A one-page PDF containing `text`, built in memory."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


# --- PDF -> fields ----------------------------------------------------------


def test_extract_text_reads_pdf_from_memory():
    text = extract_text(make_pdf(RESUME_TEXT))
    assert "Chess Engine" in text
    assert "EXPERIENCE" in text


def test_parse_resume_fields(skills):
    result = parse_resume(make_pdf(RESUME_TEXT), skills)
    assert result["skills"] == [
        "c++", "docker", "java", "kubernetes", "postgresql", "python", "rest api", "sql",
    ]
    assert (result["grad_year"], result["grad_month"]) == (2027, 5)
    assert "Software Intern, Acme Corp" in result["experience"]
    assert "Chess Engine" in result["projects"]
    assert "Chess Engine" not in result["experience"]
    assert "Jane Doe" in result["text"]


# --- Skill matching ---------------------------------------------------------


def test_symbol_skills_match(skills):
    assert extract_skills("C++, C#, .NET and Node.js", skills) == [".net", "c#", "c++", "node.js"]


def test_js_not_matched_inside_node_js(skills):
    assert "javascript" not in extract_skills("Built a server with Node.js", skills)


def test_java_not_matched_inside_javascript(skills):
    assert extract_skills("JavaScript", skills) == ["javascript"]


def test_sql_not_matched_inside_postgresql(skills):
    assert extract_skills("PostgreSQL", skills) == ["postgresql"]


def test_short_names_match_in_a_list(skills):
    found = extract_skills("Languages: Python, Go, C, R", skills)
    assert {"go", "c", "r"} <= set(found)


@pytest.mark.parametrize(
    "text", ["Interned at Google", "Go to market strategy", "Worked in R&D", "Presented to the C-suite"]
)
def test_short_names_ignored_in_ordinary_words(skills, text):
    assert not {"go", "c", "r"} & set(extract_skills(text, skills))


def test_golang_matches_go(skills):
    assert extract_skills("Wrote services in golang", skills) == ["go"]


def test_synonym_maps_to_canonical(skills):
    assert extract_skills("Deployed with k8s", skills) == ["kubernetes"]


def test_github_link_does_not_mean_git(skills):
    assert "git" not in extract_skills("github.com/janedoe", skills)


# --- Sections ---------------------------------------------------------------


def test_heading_variants_are_recognised():
    sections = split_sections("WORK EXPERIENCE\nIntern at Acme\nProjects:\nTodo app")
    assert sections["experience"] == "Intern at Acme"
    assert sections["projects"] == "Todo app"


def test_contact_lines_before_first_heading_are_dropped():
    sections = split_sections("Jane Doe\njane@example.com\nEducation\nState University")
    assert sections["education"] == "State University"
    assert "jane@example.com" not in " ".join(sections.values())


def test_other_heading_ends_previous_section():
    sections = split_sections("Projects\nTodo app\nAwards\nDean's List")
    assert sections["projects"] == "Todo app"


# --- Graduation date --------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Expected May 2027", (2027, 5)),
        ("Class of 2027", (2027, None)),
        ("Graduation: 05/2027", (2027, 5)),
        ("Anticipated Graduation Spring 2028", (2028, 5)),
    ],
)
def test_graduation_keyword_formats(text, expected):
    assert extract_graduation(text) == expected


def test_graduation_takes_end_of_education_range():
    text = "Education\nB.S. Computer Science, State University 2024 - 2027"
    assert extract_graduation(text) == (2027, None)


def test_graduate_job_title_elsewhere_does_not_win():
    text = (
        "Education\nB.S. Computer Science, State University 2024 - 2027\n"
        "Experience\nGraduate Teaching Assistant 2025"
    )
    assert extract_graduation(text) == (2027, None)


def test_no_graduation_date_returns_none():
    assert extract_graduation("Education\nState University\nSkills\nPython") is None


# --- Degree level (interview chance index) ----------------------------------
# Synthetic Education sections, written for these tests.

from resume_parser import extract_degree  # noqa: E402


@pytest.mark.parametrize("line, expected", [
    ("B.S. Computer Science, State University", "bachelors"),
    ("Bachelor of Science in Computer Science", "bachelors"),
    ("Master of Science in Computer Science", "masters"),
    ("MSc Data Science, State University", "masters"),
])
def test_extract_degree_formats(line, expected):
    assert extract_degree(f"Education\n{line}\n") == expected


def test_extract_degree_takes_highest():
    text = "Education\nPh.D. candidate, Computer Science\nB.S. Mathematics, 2022\n"
    assert extract_degree(text) == "phd"


@pytest.mark.parametrize("line", ["State University, Boston, MA", "Tools: MS Excel, Word"])
def test_extract_degree_ignores_lookalikes(line):
    assert extract_degree(f"Education\n{line}\n") is None


def test_extract_degree_only_reads_education_section():
    text = ("Education\nState University, 2027\n"
            "Experience\nResearch assistant working with PhD students\n")
    assert extract_degree(text) is None


def test_parse_resume_includes_degree(skills):
    assert parse_resume(make_pdf(RESUME_TEXT), skills)["degree"] == "bachelors"
