# Intern Match

Intern Match is a small Flask app that matches a student's resume to open computer science internships. You upload a resume PDF. The app parses it in memory and shows a review page. On that page you can correct the skills, graduation date, highest degree, experience and projects it found, add a location preference and your US work authorization, and choose whether to rank by best match or by interview chance. It then removes internships that clearly conflict with your details and scores the rest from 0 to 100. All the internships that pass are ranked once per search. You see the top 20 first, highest first, each with where it was found and an apply link, and a "View more" button shows 20 more at a time. The optional interview chance ranking is an estimate from company difficulty and posting signals, not a probability (see below). The scores are deliberately brutally honest. They use fixed anchors and are never rescaled for each search, so a weak match scores low even when it is the best one available. Full job postings come only from public job board APIs (Greenhouse, Lever, Ashby, Workable and SmartRecruiters). Besides a hand-picked company list, `discover.py` finds more companies from the public SpeedyApply internship list on GitHub, and their jobs are fetched from those same APIs. Every other internship on that list (Workday, iCIMS, company career sites, ...) is shown as a "title only" listing: just the company, title, location, age and apply link from the list, clearly labelled, with a rough score.

## Setup

Requirements: Python 3.12 or newer (developed on 3.14). The scripts find `config.toml`, `skills.toml` and the database relative to their own folder, so they work from any directory; the commands below assume you are in the project root.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python discover.py
python ingest.py
python app.py
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python discover.py
python ingest.py
python app.py
```

Then open http://127.0.0.1:5000.

- `python discover.py` (optional; its output `discovered_companies.toml` is already committed) refreshes the list of discovered companies. It reads the apply links in the "Other" table of the SpeedyApply list, keeps the Greenhouse, Lever, EU Lever, Ashby, Workable and SmartRecruiters boards that are not already in `config.toml`, checks each board's public API once, and writes the working board slugs to `discovered_companies.toml`. It prints the boards that failed and a summary.
- `python ingest.py` fetches postings for the companies in `config.toml` plus `discovered_companies.toml` and writes them to `data/jobs.db`, then adds the list's remaining rows as title-only jobs and marks which jobs are on the list. Run it again whenever you want fresh data. It prints one line per company board and a summary of the list (rows, rows covered by an API board, title-only jobs saved, rows skipped by the CS filter or as duplicates). An existing `data/jobs.db` from an older version gets the new `title_only` and `on_list` columns automatically.
- The first search (or the first `label.py` run) downloads the `all-MiniLM-L6-v2` sentence-transformers model, about 90 MB. Later runs use the local copy. The first search also embeds every job once. Those vectors are cached in the database, and each job's skills are cached in memory, so later searches are quick.

## Evaluation tools and tests

```bash
# Hand-label how relevant jobs are to one resume (0-3), appending to labels.csv
python label.py path/to/resume.pdf            # options: --per-method 10  --labels labels.csv

# Report NDCG@10 for keyword-only, embeddings-only and combined ranking
python evaluate.py path/to/resumes_folder     # option:  --labels labels.csv

# Run the test suite
pytest
```

- `label.py` shows one job at a time: title, company, location and the first 600 characters of the description. Type `0`-`3`, `s` to skip or `q` to quit. Each answer is written to `labels.csv` straight away, so quitting loses nothing, and pairs you have already labelled are skipped next time. Only the resume's file name (without `.pdf`) is stored, never its text.
- `evaluate.py` looks for resumes in the folder whose file names match the names in `labels.csv`. Keep real resumes outside the repository.
- The tests use only synthetic data. Test PDFs are generated with PyMuPDF in a temporary folder, and the sentence-transformers model is swapped for a tiny fake encoder, so `pytest` needs no network access and no model download.

## Architecture

```
  SpeedyApply list ("Other" table) --> discover.py: apply links -> board slugs,
          |                             checked once against each public API
          |                                         |
          |  config.toml (hand-picked companies)     discovered_companies.toml
          |          |                                         |
          |          +--------------------+--------------------+
          |                               |
          |                               v
          |  Greenhouse / Lever (US + EU) / Ashby / Workable / SmartRecruiters public APIs
          |          |   sources/*.py: fetch + normalize
          |          v
          |  ingest.py 1: merge company lists, keep CS internships, dedupe across boards,
          |               mark closed jobs
          |          |
          +--------> ingest.py 2 (after all API boards): rows on boards NOT fetched above ->
                     sources/speedyapply.py title-only jobs (no description) -> same CS
                     filter + dedupe (API data wins) + closing; then set on_list per job
          |
          v
  SQLite data/jobs.db  -- jobs table, embeddings table (vector cache)
          |
          v
  matching.py
    score_jobs:   BM25 ratio ---------\     (every open job, so scores
                  embedding cosine ----+--> weighted sum (config) -> 0-100
                  (cached vectors)     |     never depend on the filters)
                  skill overlap ------/
          |
          v
    filter_jobs:  work authorization | graduation year | location | degree
          |       (clear conflict -> drop, unknown -> keep + label)
          v
    sort -> group same posting in many cities
          |
          v
    accessibility: company difficulty | degree | grad fit | required skills | age | openings
          |       interview index = match score * accessibility (* boost if < 3 days old)
          v
    (re-sort by interview index if chosen) -> every kept job, ranked
          |       (the page shows 20 at a time; "View more" reveals the next 20)
          |
          v
  app.py (Flask + Jinja)
    GET /  -> POST /review -> POST /results

  Resume PDF --> resume_parser.py (in memory only) --> review form
             (text carried to /results in a hidden form field, never saved)
```

| File | Responsibility |
|---|---|
| `config.toml` | Database path, hand-picked company board slugs per job board, discovery source, display names for Lever/Ashby slugs, ranking weights, calibration anchors, interview chance settings, company difficulty ratings (`[selectivity]`) |
| `discover.py` | Finds more companies: parses the SpeedyApply "Other" table, turns apply links on boards with a public API into board slugs, verifies them, writes `discovered_companies.toml` |
| `discovered_companies.toml` | Generated by `discover.py` (do not edit by hand): discovered board slugs per job board and Lever/Ashby display names from the list |
| `skills.toml` | Skills list: canonical name to synonyms, plus case-sensitive short names (Go, R, C) |
| `db.py` | Creates the `jobs` and `embeddings` tables (and adds columns missing from an older file); `open_jobs()` |
| `sources/__init__.py` | Shared HTTP GET for JSON and text (stdlib `urllib`) and HTML-to-text |
| `sources/greenhouse.py`, `lever.py` (US and EU), `ashby.py`, `workable.py`, `smartrecruiters.py` | Fetch one company's board and normalize each posting into the same dict |
| `sources/speedyapply.py` | Parses the SpeedyApply tables (shared with `discover.py`), maps apply links to board slugs and job ids, builds title-only jobs |
| `ingest.py` | Merging hand-picked and discovered companies, CS-internship title filter, company display names, cross-board dedupe, upsert, marking closed jobs, title-only listings, the `on_list` marker |
| `resume_parser.py` | PDF text (PyMuPDF), skills, sections, graduation date, highest degree |
| `matching.py` | The three scoring signals, embedding cache, combining, filters, interview chance index, ranking |
| `app.py` | Flask routes, upload checks, review form handling |
| `templates/`, `static/style.css` | Three pages (upload, review, results) and plain CSS |
| `label.py` | Command-line hand-labelling with pooled candidates |
| `evaluate.py` | NDCG@10 per ranking method over hand labels |
| `tests/` | pytest suite for ingestion, company discovery, parsing, matching, the web app and evaluation |

## How scoring works

Every open job gets three signals, and each signal is mapped to a value from 0 to 1. The filters are applied after scoring (see the design decisions below).

1. **Keyword (BM25).** `rank-bm25` (BM25Okapi) is built over the texts (title plus description) of all open jobs. The resume query is its unique tokens: the edited skills, experience and projects, then the full resume text. A raw BM25 score depends on the query and the posting's length, so it can't be compared between jobs. Instead, each job's score for the resume is divided by that job's score for its own unique words, which is the best any query could do. That ratio is then divided by the anchor `bm25_full` and clamped to [0, 1].

   The denominator has a floor: it is the job's own-words score or the *median* own-words score of all open jobs, whichever is larger. A posting can't earn full keyword marks just by being short. It needs at least a typical posting's worth of content to count as fully covered. Without the floor, a posting with an empty description had an own-words score close to zero, so one shared title word gave it a perfect keyword score. In the December 2026 data that lifted a help-desk resume to 67 for an empty "Systems Engineering Intern" posting. Each job's own-words score is computed against that job only (`get_batch_scores(words, [i])`), not against the whole corpus.
2. **Meaning (embeddings).** The resume and each job are embedded with `all-MiniLM-L6-v2` as normalised vectors, and the cosine similarity is mapped linearly so that `cosine_low` gives 0 and `cosine_high` gives 1, clamped.
3. **Skills.** This is the share of the job's skills that the resume has. A job's skills are the entries from `skills.toml` found in its text. The resume's skills are the ones shown on the review page, after any corrections.

The final score is `round(100 * (0.3 * bm25 + 0.4 * embedding + 0.3 * skills))`. The weights come from `[ranking]` in `config.toml`.

**When a job names no known skills**, its skill share would be 0/0. Instead of counting that as zero, the skills signal is dropped for that job, and the score uses only the other two signals, with their weights scaled up to sum to 1: `(0.3 * bm25 + 0.4 * embedding) / 0.7`.

**Calibration anchors** (`[calibration]` in `config.toml`):

| Anchor | Value | Meaning |
|---|---|---|
| `bm25_full` | 0.15 | BM25 ratio counted as a perfect keyword match |
| `cosine_low` | 0.20 | Cosine at or below this counts as no match |
| `cosine_high` | 0.70 | Cosine at or above this counts as a perfect match |

These values are judgment calls. They were chosen once by scoring the 118 open internships in the December 2026 snapshot of the database with three made-up calibration resumes: a strong software engineering student, a help-desk student with basic Python, and a pastry chef. None of the three was saved. The reasoning, as recorded in `config.toml`:

- Postings are long and full of company boilerplate, so the BM25 ratio is always small. The strong resume peaked at 0.10 (median 0.044) and the chef reached 0.028. Setting 0.15 leaves headroom, so even the best keyword match observed scores about 0.7 on this signal.
- MiniLM gives unrelated text a cosine of about 0.15-0.20 (the chef had a median of 0.15 and a 90th percentile of 0.20), so 0.20 means "no match". The strong resume peaked at 0.57, and setting the top anchor at 0.70 keeps near-perfect matches rare.

The anchors were rechecked after company discovery grew the pool to 541 open internships (December 2026), with the same three resumes and the BM25 floor in place. The strong resume's top 20 scored 61-73 (it was 59-71 on the 118 jobs), the help-desk resume's 28-42 (was 20-32) and the chef's 6-12 (was 4-11). The strong resume's BM25 ratio peaked at 0.099 (median 0.040), and the chef's cosine 90th percentile was 0.21. The numbers stayed close, so the anchors were left unchanged. The help-desk range is higher mainly because the larger pool has more postings whose few named skills (HTML, CSS, Python) the resume fully covers.

**Why there is no per-search rescaling.** A common approach is to min-max normalise scores within each search, so that the best result always scores close to 100. That would show a pastry chef a "95/100" software internship. Fixed anchors make a score mean the same thing for every resume, so a weak resume gets low numbers. The trade-off is that the anchors are tuned to this data set and these postings and may need revisiting as the job pool changes.

On the results page, scores of 70 and above are shown in one colour, 40-69 in another and below 40 in a third.

### Interview chance index

The review page has a "Rank by" choice: "Best match" (the default) or "Interview chance". Every result gets both numbers. The one the list is sorted by is shown large, and the other is shown small next to it.

`interview_index = min(100, round(match_score * accessibility * boost))`

`boost` is `new_posting_boost` (1.10) when the posting is less than `new_posting_days` (3) old, and 1.0 otherwise (including when the posting date is unknown; a date slightly in the future counts as new). A brand-new posting has the smallest applicant pool, so applying early is a real advantage. Both numbers are judgment calls. The boost applies to the interview chance index only: the match score measures resume fit, and posting age says nothing about fit. Boosted jobs show "new posting" in the grey line on the results page. The `freshness` signal below is separate and unchanged.

Accessibility is a number from 0 to 1 that asks: if this job fits you, how likely is something to stop you getting an interview? It uses the posting, the resume and a company difficulty rating from `config.toml`. It is **an estimate, not a probability**. There are no interview outcomes to fit it to, so it can't be one, and the results page says so. It is the weighted average of six signals, with weights from `[interview]` in `config.toml`:

| Signal | Weight | Value |
|---|---|---|
| `company` | 0.35 | How hard the company is to get an interview at, from `[selectivity]` (see below): `very_hard` 0.4, `hard` 0.6, `moderate` 0.8, and `unlisted` 0.9 for any company not rated. |
| `required_skills` | 0.25 | 1 - (missing required skills / required skills). Required skills are the `skills.toml` skills in the title and the description up to the first "Preferred qualifications" / "Bonus" / "Nice to haves" heading. With no such heading the whole posting counts as required. 1.0 if no known skills are named. |
| `degree` | 0.15 | 1.0, or `degree_preferred_penalty` (0.6) when the posting prefers a higher degree than the student's ("Graduate degrees are preferred"). An unknown degree isn't penalised. |
| `grad_fit` | 0.10 | 1.0 when the posting names graduation years and the student's year is one of them. `grad_unstated` (0.85) when it names none or the student's year is unknown. |
| `freshness` | 0.10 | 1.0 up to `fresh_days` (14) old, then linear down to `stale_floor` (0.7) at `stale_days` (90) or older. `freshness_unknown` (0.85) without a date. Measured from today's date. |
| `openings` | 0.05 | Distinct locations listed for the posting (after merging the same posting across cities): one gives `openings_single` (0.9), `openings_full` (4) or more give 1.0, linear in between. |

When ranking by interview chance, the grey line shows "Missing required: ..." instead of every missing skill, and for a rated company it adds the rating and what it is based on: "company difficulty: very hard (sourced)", "company difficulty: hard (intern pay ~$48/hr, 3 data points)" or "company difficulty: hard (your rating)" (see below).

All of these numbers are judgment calls. Company difficulty weighs most: at a company that gets tens of thousands of applications for a few hundred seats, even a strong fit rarely turns into an interview, and nothing in the posting shows that. Required skills come next because a missing must-have is the clearest reason a screener says no. The degree penalty follows, because a "preferred" higher degree is an explicit signal about who the team wants. Posting age and number of locations are weak hints (older postings have had more applicants; more locations suggests more seats), so their effects are kept small. Because accessibility is an average of signals that mostly have floors, it can't fall below about 0.43 (a `very_hard` company with every required skill missing and every other penalty at once), and with every posting signal perfect it is 0.965 at an unlisted company and at most 0.93 at a rated one. For a made-up bachelor's student resume checked against the December 2026 data it ranged from 0.49 to 0.95 (median 0.71) over the 399 jobs that passed the filters. So the match score still dominates, and the index mostly reorders jobs with similar match scores. The new-posting boost is applied on top of accessibility; at 1.10 it lifts a 60 to 66, so it also only reorders jobs with similar scores.

#### Company difficulty

`[selectivity.companies]` in `config.toml` maps a company's display name to a tier, and `[selectivity]` gives each tier its value:

| Tier | Value | Meaning |
|---|---|---|
| `very_hard` | 0.4 | Very few applicants get an interview |
| `hard` | 0.6 | Clearly harder than average |
| `moderate` | 0.8 | Somewhat competitive |
| `unlisted` | 0.9 | Any company not in the list |

`unlisted` is deliberately a little easier than every listed tier: the rated companies are the ones that pay interns the most, so a company outside the list is assumed to be somewhat easier to get an interview at. Names are matched ignoring case, spaces and punctuation, so "CVS Health" and "cvs health" are the same company. A tier name that isn't one of the three (for example a typo like `"very hard"`) stops the search with a clear error instead of silently counting as unlisted.

The repository ships with 90 rated companies: 31 `very_hard`, 34 `hard` and 24 `moderate` (plus CVS Health, below). The results page shows one of three labels next to a rating:

| Label | Meaning | Where it comes from |
|---|---|---|
| `(sourced)` | Published application and internship counts | `[selectivity.sources]` (2 companies) |
| `(intern pay ~$62/hr, 7 data points)` | Rated from the company's intern pay | `[selectivity.basis]` (89 entries; 88 shown with this label, because Gecko Robotics is shown as sourced) |
| `(your rating)` | A rating you added by hand | an entry in `[selectivity.companies]` with neither of the above |

**Sourced ratings.** Only two companies have published internship selectivity figures. Each has its source URL in `[selectivity.sources]`:

- **Gecko Robotics**, `very_hard`: more than 40,000 applications for 32 internship roles in 2024, a 0.08% hire rate ([Fortune, February 2025](https://fortune.com/2025/02/27/gecko-robotics-accepts-1-percent-internship-applications-candidates-qualities/)). Its intern pay (~$65/hr) puts it in the same tier.
- **CVS Health**, `very_hard`: approximately 50,000 applications for about 300 corporate internship roles a year, about 0.6%, as stated by CVS Health recruiters and summarised by the [University of South Carolina (April 2026)](https://research.cec.sc.edu/files/cyberinfra/files/documents/cvs-health-summary-4.20.2026.pdf).

In December 2026 we took the 100 companies with the most internship listings in the SpeedyApply list and searched for published numbers on how many internship applications each receives and how many interviews or offers it gives. Only company sources and reputable press counted. Only those 2 of the 100 had a credible figure for the internship program itself; most had nothing public. Every figure found, with its URL, quote, source quality, scope and year, is in [`docs/company_selectivity_research.json`](docs/company_selectivity_research.json). Weighting companies by how often they appear in the list was rejected: listing count measures how much a company posts, not how hard it is to get in.

**Pay-based ratings.** Every other rating uses intern pay as a proxy. On 2026-12-22 we collected the hourly intern pay of all 136 companies with open internships in the database, from three sources: the pay range in the company's own job postings, the pay field of its public Ashby or Lever job board API, and, only for the 9 companies with neither, Levels.fyi self-reported software engineer intern pay. Monthly pay was divided by 173.33, weekly by 40, biweekly by 80 and annual by 2080; ranges count as their midpoint, the undergraduate rate is used when a posting lists rates by degree, and non-USD pay was left out. A company's rating comes from the median of its pay points:

| Median intern pay | Tier | Companies |
|---|---|---|
| $55/hr or more | `very_hard` | 31 |
| $42 to $55/hr | `hard` | 34 |
| $30 to $42/hr | `moderate` | 24 |
| under $30/hr, or no pay found | not rated (`unlisted`, 0.9) | 47 |

Every pay point, with the posting's job id or the Levels.fyi URL, the raw text it was read from, and the method (including three cases where a posting's stated pay interval was clearly wrong and was read the other way), is in [`docs/company_pay_evidence.json`](docs/company_pay_evidence.json).

**Why pay, and its limits.** Higher-paying internships attract more applicants for the same number of seats, so pay tracks how hard an interview is to get, and unlike selectivity it is published for most companies. But it is a proxy, not a measurement: a company can pay well and still hire many interns, or pay modestly and be very selective. The thresholds are judgment calls. Some ratings are thin: 26 rated companies rest on a single data point, and the Levels.fyi figures for Bandwidth (Summer 2023) and Podium (one Summer 2022 report, below $30, so unrated) are older than the rest. The 47 unrated companies, including the 31 with no pay found at all, get `unlisted` (0.9), the easiest value, which may flatter some of them.

**Overriding a rating.** Edit `config.toml`. To change a company's tier, change its line under `[selectivity.companies]`. To rate a company yourself, add a line using the company name as the results page shows it:

```toml
[selectivity.companies]
"Acme Corp" = "hard"  # my judgment
```

A rating with no `[selectivity.basis]` or `[selectivity.sources]` entry is shown as "(your rating)", so if you change a pay-based tier for another reason, delete its basis line too.

## Design decisions and trade-offs

- **Rule-based parsing plus an editable review page.** The parser uses regexes and a skills list rather than a model, so every extracted field can be explained. Rules will sometimes miss or misread things, so the review page lets the student fix the skills, graduation date, experience and projects before ranking. The corrected values are the ones used for ranking.
- **Skill matching with explicit lookarounds.** `\b` word boundaries don't work for names like `C++`, `C#`, `.NET` or `Node.js`. The skill regexes use `(?<![\w+#.])` before and `(?![\w+#])` after instead. As a result `java` does not match inside `javascript`, `js` does not match inside `Node.js` and `C` does not match inside `C++`. Synonyms map to one canonical name (for example `golang` maps to `go` and `k8s` maps to `kubernetes`).
- **Go, R and C only count inside a list.** These names are also ordinary words or letters ("Go to market", "R&D", "R. Smith", "Grade C"). They only count when written in exactly that case and placed like a list item, for example after a comma, colon, slash, bullet or the start of a line, and before a separator or the end of a line. Unambiguous synonyms such as `golang` still match anywhere. The cost is that a sentence like "built a service in Go" is missed. The student can add the skill on the review page.
- **Score first, filter second.** BM25 works out how rare each word is from the set of jobs it is given, so scoring only the jobs that passed the filters would make a job's score change with the location or work-authorization settings. `matching.rank` therefore scores every open job and then drops the ones the filters exclude. `label.py`, `evaluate.py` and the `bm25_full` calibration also score all open jobs, so they all see the same word statistics as the app.
- **Filters only exclude on clear evidence.** A job is dropped only when it clearly conflicts with the student's details. When a job doesn't say, it stays and gets a grey label on the results page, such as "grad date not stated", "location unclear", "work authorization not stated", "may not sponsor visas", "security clearance may be required" or "degree level not checked". Wrongly dropping a good internship costs more than showing one with a caveat.
- **Work authorization rules.**
  - *US citizen:* never excluded.
  - *Permanent resident:* excluded only by "US citizen required" wording or a required US security clearance. Clearances need citizenship. Sponsorship wording is ignored, because green-card holders don't need sponsorship.
  - *Needs sponsorship:* also excluded by clear "no sponsorship" wording ("unable to sponsor", "will not sponsor", ...) and by "US person required". Export-control law counts both citizens and permanent residents as US persons, so this wording excludes only students who need sponsorship.
  - *Other / prefer not to say:* never excluded. The matching requirement is shown as a label instead.
  - A clearance mention excludes only when the text right after it says it is required, and nothing says it is optional. Hedged wording ("may not be able to ... sponsor") is labelled, not excluded. The word "citizenship" on its own is ignored, because it appears in every equal-opportunity statement.
- **Graduation is compared by year, leniently.** The job's accepted graduation years come from phrases such as "Grad Year: Spring 2028" or "graduating between December 2027 and June 2028". Any year in between also counts, and "or later" or "by June 2028" leave one end open. The student's month is collected but not compared, so a December 2027 graduate is not excluded from a "graduating Spring 2027" role over the month alone. If the student's graduation year is unknown, nothing is excluded.
- **Degree level: required excludes, preferred only lowers the interview chance.** The parser takes the highest degree named in the resume's Education section (bachelor's, master's or PhD; plain "BS"/"MS" only count before "in" or "of", so "MS Excel" or "Boston, MA" isn't read as a degree), and the review page lets the student correct it. A job's degree level is the *lowest* degree it accepts. A degree in the title ("PhD Intern", "Master's Machine Learning Engineer, Intern") counts, and so does a degree named shortly after a requirement phrase such as "currently pursuing", "enrolled in", "working towards" or "pursuit of". So a "PhD Software Engineer Intern" whose text says "working towards a M.S. or Ph.D." is treated as a master's job, and any requirement that also lists a bachelor's opens the job to undergraduates. A clear requirement above the student's degree excludes the job, so a bachelor's student doesn't see PhD-only internships. A *preferred* higher degree never excludes. It lowers the interview chance instead. If the student's degree is unknown, degree-specific jobs are kept and labelled "degree level not checked". In the December 2026 data (118 open internships), 32 postings have a clear master's or PhD requirement (18 PhD, 14 master's; 22 found from the title, 10 only from the description), and 1 prefers a graduate degree.
- **Company difficulty is the largest interview signal, rated from intern pay.** How competitive a company is matters more for getting an interview than anything a posting says, so the `company` signal has the largest weight (0.35). Published selectivity figures barely exist (2 of the 100 companies most often listed in the SpeedyApply list), so the other ratings use median intern pay as a proxy: it is public for most companies and higher pay draws more applicants. Each rating is labelled on the results page with what it rests on ("sourced", "intern pay ~$X/hr, n data points" or "your rating"), and every pay point is in `docs/company_pay_evidence.json`. Unrated companies get a value slightly easier than any rated tier. Listing counts were not used as a proxy because posting a lot says nothing about selectivity.
- **The interview chance index multiplies, it doesn't add.** A poor match can't become a top "interview chance" just because the posting is new or lists many cities: accessibility can only scale the match score down, and the only upward adjustment is the new-posting boost, a 10% multiplier (capped at 100) for postings under 3 days old, so a 30 can become at most 33. It is computed after same-posting grouping, so the openings signal sees every city of a posting, and the list is re-sorted only after that. Filtering and the match score are unchanged, and `label.py` and `evaluate.py` still evaluate the match ranking only.
- **Location is a plain substring match.** "New York" matches "New York, NY (HQ)", but "NYC" does not match "New York", and the review page says so. A remote job is kept when "Remote is fine" is ticked. Jobs with an empty or vague location (for example "In-Office" or "Hybrid") are kept and labelled "location unclear". An alias table would catch more cases, but it would be another thing to maintain and explain.
- **The SpeedyApply list: APIs first, title-only for the rest, never scraping.** `discover.py` and `ingest.py` read only the "Other" table of the list (not FAANG+ or Quant).
  - *Rows on a board with a public API get full data from that API.* The apply link gives the board: `job-boards.greenhouse.io/{slug}/jobs/123`, `boards.greenhouse.io/{slug}/...` (or `boards.greenhouse.io/embed/job_app?for={slug}`), `jobs.lever.co/{slug}/...`, `jobs.eu.lever.co/{slug}/...`, `jobs.ashbyhq.com/{slug}/...`, `apply.workable.com/{slug}/j/{shortcode}` or `jobs.smartrecruiters.com/{company}/{id}-...`. Slugs are compared case-insensitively, ones already in `config.toml` are skipped, and each new one is kept only if its board API answers. The company name from the list becomes the display name for Lever and Ashby boards, whose APIs give only the slug; `config.toml` wins if both name a slug. Ingestion takes each such company's whole board through the same CS-internship title filter, not only the role the list mentions, so it can find internships the list doesn't have, and a listed role whose title the filter rejects (for example "Manufacturing Software Engineering Intern") is not shown.
  - *Every other row becomes a "title only" job.* About two thirds of the rows link to Workday, iCIMS, Oracle, ADP or a company's own site. None of these offers an official public job API we can use, and scraping them is against this project's rules (and brittle). So these rows are stored with only what the table says: company, title, location, apply link, and a posting date worked out from the Age column ("3d" means 3 days before the ingest run; "h", "w" and "mo" are understood too, anything else gives no date). Their id is a short hash of the apply link, so it stays the same between runs, and rows that leave the table are closed like any other job. They go through the same CS title filter and the same company + title + location dedupe, and they are ingested after every API board so that an API copy of the same job always wins. A row on a board with an API that could not be fetched this run also comes in as title-only, so a failing board doesn't hide its listings.
  - *Marking and scoring.* Title-only jobs show "Found on the SpeedyApply list (title only)" and the label "title only: limited info, score is rough". API jobs whose job id appears in one of the list's apply links show "· Listed on SpeedyApply" (the `on_list` column, recomputed on every ingest run). Title-only jobs are scored with what exists: BM25 over the title (the median floor in `bm25_component` keeps a short text from earning full keyword marks), and an embedding of the title plus the company name. The skills component is left out for them, because a title that names one skill ("Java Developer Intern") would otherwise count as matching 100% of the job's skills; in a check with a made-up SWE resume that alone put title-only jobs at the top of their group with scores up to 56. The required-skills signal is also left out of their interview chance (the other five signals are averaged), instead of scoring them 1.0 for "names no skill you lack". Degree, graduation and work-authorization checks find nothing in an empty description, so they report "not stated" exactly as for any posting that doesn't say; nothing is excluded or boosted because the text is missing. A degree named in the title ("PhD Intern") still counts, since the title is real data. On the December 2026 data (1059 open internships, 322 of them title-only) a made-up SWE resume, never saved, gave title-only jobs a median match score of 27 (max 45) against 32 (max 74) for full postings, and none of them reached its top 20.
  - *Trade-off.* A title-only job can't be checked for sponsorship, clearance or graduation-year rules, and its score is rough, so the student has to read the posting before applying. Leaving these rows out would hide most of the list; showing them with a clear label is the honest middle.
- **Closed jobs are marked, not deleted.** Each ingest run marks a company's jobs that are no longer listed as `is_open = 0`, which keeps their history (`first_seen`, `last_seen`) and keeps any hand labels pointing at real rows. If a fetch fails (network error, changed API), that company is skipped and none of its jobs are closed. A temporary outage should not look like every posting disappearing.
- **Deduplication at two levels.** At ingest time, the same company, title and location (after lower-casing and stripping punctuation) counts as one job, even when it is posted on two boards. At display time, results with the same company and title, such as one internship posted separately for several cities, are collapsed into one row that lists all the locations and keeps the best score.
- **Embedding cache keyed by a text hash.** Embedding about a hundred long postings on every search would be slow. Each job's vector is stored in the `embeddings` table with the SHA-256 of the exact text that was embedded. A vector is recomputed only when that text changes, for example when a posting is edited.
- **Job skills cached in memory.** Finding a job's skills runs about a hundred regexes over a long posting, and each search needs it twice per job (all skills and required skills). Job texts rarely change between searches, so `matching.job_skills` keeps the results in an `lru_cache` (at most 4096 texts, about 2000 jobs) keyed by the exact text and the skills patterns. The resume's skills are never cached, because they change with every search. With 541 jobs this took a search from about 11 seconds to about 2 after the first one.
- **The model reads only the first 256 word pieces.** `all-MiniLM-L6-v2` truncates its input, so a job's embedding mostly reflects its title and opening paragraphs. This is one reason BM25 and skill overlap, which read the whole posting, are kept alongside it.
- **Resumes are never stored.** The upload is read into memory, parsed with PyMuPDF from a byte stream, and never written to disk or the database. The extracted text goes from the review page to the results page in a hidden form field, so the server holds nothing between requests. Uploads are limited to 5 MB through Flask's `MAX_CONTENT_LENGTH`, with a friendly 413 page. A file must have a `.pdf` name and start with the `%PDF` bytes. Damaged or text-less (scanned) PDFs get a clear error message.
- **The standard library where possible.** HTTP uses `urllib.request` and config uses `tomllib`, so the dependencies stay at the required stack: Flask, PyMuPDF, rank-bm25, sentence-transformers (with PyTorch) and pytest. No `requests`, pandas, vector database or frontend framework.
- **Pooling and labelled-only NDCG for evaluation.** See below.

## Evaluation

**Labelling workflow.** `label.py` scores every open job for a resume with all three methods, without filters, because evaluation measures ranking, not filtering. It takes the top 10 from each method (keyword-only, embeddings-only and combined), merges them and shuffles them. This is *pooling*. If only the combined method's top 10 were labelled, the labels would favour that method. Pooling gives each method's picks a fair chance, and shuffling hides which method found a job. Labels use a 0-3 scale: 0 not relevant, 1 somewhat, 2 good, 3 great.

**NDCG@10.** For one resume, each method's ranking of the labelled jobs is read from the top. A job with label `rel` is worth `2^rel - 1`, divided by `log2(rank + 1)` so the top positions count most. The sum is the DCG. Dividing it by the DCG of the best possible order of the same labels gives NDCG, where 1.0 is a perfect order. `evaluate.py` computes this over the labelled jobs only. Unlabelled jobs are not assumed to be irrelevant. It reports the mean for each method, with the number of resumes and labels used. A resume is skipped, with the reason printed, if it has fewer than 10 usable labels or if every label is 0 (NDCG is undefined then). Labelled jobs that are no longer in the database are ignored and reported.

**Results.** No evaluation results are included yet, because no resume-job pairs have been hand-labelled. Run `python label.py` on a few resumes, then `python evaluate.py`, to produce real numbers.

## Limitations and future work

- The calibration anchors and weights are judgment calls based on three made-up resumes, not values fitted to labelled data. Once labels exist, they could be tuned against NDCG.
- The interview chance index is not validated against real interview outcomes. Its weights are judgment calls, it can only see what a posting says, and company difficulty is measured for just two companies; the other ratings use intern pay as a proxy, some from a single data point, and companies with low or unknown pay are all treated alike.
- Parsing is rule-based and tuned to common US resume layouts. Unusual headings, multi-column PDFs or scanned resumes will parse poorly, and the review page is the fallback.
- Requirement detection (sponsorship, clearance, graduation years) uses regex over English phrasing and will miss unusual wording. Missed requirements show up as "not stated" labels rather than exclusions.
- Location matching has no aliases ("NYC", "SF", "Bay Area").
- Title-only listings (from the SpeedyApply table) have no description, so their filters can't check sponsorship, clearance or graduation years, and their score uses only the title and company name. They tend to score lower than full postings; that reflects missing information, not a worse fit. Their posting date comes from the table's Age column and is only as accurate as that.
- SmartRecruiters boards of very large employers are big (Bosch Group has about 5000 postings, so about 50 list requests per run) and include internships worldwide; location preferences are the way to narrow them down.
- The company list is hand-picked in `config.toml`, plus the companies `discover.py` finds in the SpeedyApply list. Lever and Ashby return no company name, so their companies are shown as the capitalised board slug ("zoox" becomes "Zoox") unless `[company_names]` in `config.toml` gives a display name (for example `openai = "OpenAI"`). A new slug that capitalises badly needs an entry there. Discovered Lever and Ashby boards get their name from the list instead.
- The CS-internship filter is based on job titles only. Titles with words for other kinds of engineering ("Hardware", "Mechanical", "Industrial", "Process", "Aerospace", "Supply Chain Engineer", ...) are dropped. "Quality", "Field" and a plain "Supply Chain" are deliberately not on the list: in the December 2026 data they appear in real software roles ("Software Quality Engineer", a Field Test Engineer role asking for a CS degree, a Supply Chain Tooling role writing Python and SQL). So a few non-CS roles still get through, and an excluded word can wrongly drop a software role such as a hypothetical "Aerospace Software Engineer Intern".
- There is no scheduled ingestion. Run `discover.py` and `ingest.py` manually to refresh the data.
- The first search after the app starts is slow: with 541 open internships it took 8.6 seconds (not counting the model load or first-time embeddings), most of it running the skill regexes over every posting. Job skills are then kept in an in-memory cache (`matching.job_skills`, an `lru_cache` keyed by the exact text), so later searches took about 2 seconds, including ones with a different resume. The cache is lost when the app restarts, and an edited posting is extracted again.

## Data sources

Full job postings come only from public, unauthenticated job board APIs (all checked December 2026):

| Board | Endpoint |
|---|---|
| Greenhouse | `boards-api.greenhouse.io/v1/boards/{company}/jobs?content=true` |
| Lever | `api.lever.co/v0/postings/{company}?mode=json` |
| Lever (EU boards, `jobs.eu.lever.co` links) | `api.eu.lever.co/v0/postings/{company}?mode=json` (source `lever_eu`) |
| Ashby | `api.ashbyhq.com/posting-api/job-board/{company}` |
| Workable | `apply.workable.com/api/v1/widget/accounts/{company}?details=true` (Workable's public job widget endpoint; includes descriptions) |
| SmartRecruiters | `api.smartrecruiters.com/v1/companies/{company}/postings` (list, 100 per page) and `.../postings/{id}` (description; requested only for postings whose title passes the CS-internship filter) |

These are used for the companies in `config.toml` and `discovered_companies.toml`. No site is scraped, and no LinkedIn, Indeed or other aggregator data is used.

Internship list: [SpeedyApply 2027-SWE-College-Jobs](https://github.com/speedyapply/2027-SWE-College-Jobs) on GitHub, "Other" section. Thanks to the SpeedyApply project for maintaining it. The README is downloaded from `raw.githubusercontent.com` (a plain file download). Its apply links are used to discover company boards, and its rows that no public API covers are shown as title-only listings with only the company, title, location, age and apply link from the table. Their apply links are never opened by this app.
