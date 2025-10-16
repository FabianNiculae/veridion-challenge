## Company Matching System

Bine ati venit!/Welcome to my solution to this challenging :) but enjoyable problem that I was given. In this repository I implemented a two-stage company matching pipeline designed to be fast (for proof of concept usage), interpretable, and reliable on commodity hardware. It combines deterministic fuzzy/rule logic with a small local LLM (Qwen2.5-0.5B-Instruct) with web search Retrieval-Augmented
Generation (RAG) as a fallback, only when necessary. This is done by using DuckDuckGo search (via ddgs library, no API
key needed for easier testing) to find company information on the web. Once the web search is done, I run a few simple rules to catch easy matches before letting the LLM handle the tricky stuff. If the rules don’t catch a match, the LLM steps in as the final decision-maker, using both the web-scraped data and the CSV information.

This README explains not just what happens, but why each choice was made, including trade‑offs I considered while making this challenge.
Please check the PNG file for an activity diagram that illustrates the optimal way to visualize the processes and decision-making flow within the code. Some comments and explanations about the decisions are also included directly in the code within the relevant functions.


## End‑to‑end flow (what happens and why)

1) Load CSV input data

2) Fuzzy name scoring (best candidate per input)
- I normalize text (lowercasing, punctuation spacing, whitespace collapsing) to reduce arbitrary variance that hurts matching (based on what I found in some research papers as "best" practices for this type of problems)
- I compare the input name against three candidate sources: `company_name`, `company_legal_names`, and `company_commercial_names` (pipe‑separated (|)lists included). Why three? Real companies often appear with slightly different legal and commercial variants, restricting to one source misses legit matches.
- I compute an overall best match per input row using `rapidfuzz` token set ration, storing the best matching name and its source column. Token set ratio was used because it measures similarity between two strings by comparing their unique token sets (words), ignoring duplicates and word order. Mathematically, it computes the Levenshtein similarity between combinations of common and unique tokens and returns the maximum normalized ratio. From research I found that this might be the best ratio to use for company names as ignores word order (compared to token sort ratio), reduces noise from suffixes like Ltd. Inc. etc. and handles partial overlaps much better than other ratios.

3) Location scoring with field‑specific weights
- Location fields behave differently: country code/postcode are standardized (good for exact matches); city/street often vary (I applu a rapidfuzz ratio). I mix exact and fuzzy checks with weights chosen to down‑weight noisy fields and up‑weight robust ones.

4) Total score and uncertainty thresholds
- I compute `total_score = NAME_WEIGHT * name_score + LOCATION_WEIGHT * location_score`.
- Rows are “certain” if both name and location scores clear their thresholds; otherwise “uncertain”. Thresholds are deliberately conservative to reduce false positives in the fuzzy‑only path (still there might be false positives)

5) For uncertain rows: retrieve web evidence (Retrieval-Augmented Generation)
- I query DuckDuckGo for both the input and candidate company. I also fetch the candidate’s website (if present) and extract useful text (About/Company sections, meta description, main content).
- Why DuckDuckGo + scraping? For this proof-of-concept I chose a simple approach that requires no API keys, so it’s easy to test and run locally.
- I deliberately pause 3 seconds between searches and 2 seconds between row comparisons to avoid rate limiting. Retries wait 6 seconds.(Initially, I was using the older duckduckgo_search library, which is now deprecated, and it had some issues with rate limiting. With the current setup using ddgs, everything works smoothly. The waiting times could probably be reduced, but I kept them conservative for stability.)

6) Rule‑based decision system (pre‑LLM)
designed three rules, ordered from the strongest to the most permissive, so that easily deducible points can be identified because sometimes, this small-parameter model sometimes fails to recognize them, due to its limited capacity.

- Rule 1 — Mutual cross‑mentions (web text)
  - If “Company A” appears in B’s web results and “Company B” appears in A’s results, I conclude they are the same (or directly linked). 

- Rule 2 — Domain overlap (web + CSV)
  - I extract domains from both sides’ web results and add the candidate’s official `website_domain`/derived domain. I intersect the sets and remove “junk” domains (social, directories, large news sites) unless the domain equals the official CSV domain — that authoritative domain always survives filtering.
  - Why filter? Without it, unrelated companies mentioned on widely used platforms (e.g., linkedin.com) would trigger false positives.

- Rule 3 — Similar core names AND one‑sided mention (web text)
  - I strip legal suffixes (Ltd, Inc, GmbH, etc.) and compare core names. If they’re similar and at least one side mentions the other in web results, I accept the match. Why the extra mention requirement? Similar names alone aren’t sufficient (many names are common), but a web mention ties them together.

 Small LLMs can hallucinate under pressure; deterministic rules provide trustworthy results quickly. They also help constrain what the LLM needs to handle, cutting cost and latency.

7) LLM fallback (only if no rule applies)
- I build a concise, structured prompt that includes: Company A/B names, brief structured info, and key signals (domains, social/context, extracted notes). This prompt worked best after testing 30–40 variations, many of which focused too heavily on company names. While it may not be perfect, the large language model plays a key role in interpreting the data. For production, a larger model or a paid LLM API (e.g., OpenAI API) would be recommended for improved accuracy and reliability.


8) Outputs
- “Good” fuzzy‑only matches written to `good_matches.csv` for easy spreadsheet review.
- Uncertain matches resolved by rules/LLM written to `uncertain_matches_with_verdicts.csv` with verdict, optional confidence, and supporting context.
- A lightweight, append‑only log `llm_verdicts.txt` can be tailed during runs

## How to run

1) Create and activate a virtual environment

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies
```bash
pip install -U pip
pip install -r requirements.txt
# (contributors) pip install -r requirements-dev.txt
```

3) Ensure input exists
- Confirm `data/presales_data_sample.csv` is present.

4) Run the pipeline
```bash
python company_matching_pipeline.py
```

5) Review outputs
- `good_matches.csv` and `uncertain_matches_with_verdicts.csv`
- Optional log: `llm_verdicts.txt`

Notes:
- GPU will be used if available CPU.


## A quick tour of the code

Here’s what each function does. File: `company_matching_pipeline.py`.

- `normalize_text(value)`
  - Cleans strings (lowercase, sane punctuation handling, collapses spaces) so fuzzy matching compares the right things.

- `split_names(value)`
  - Parses a `|`-separated list of names (legal/commercial), trims, dedupes, keeps order.

- `parse_locations(value)`
  - Breaks the `locations` field into country, region, city, postcode, street, number for each entry.

- `exact_equal(a, b)`
  - Strict compare (after trim). Great for standardized fields like country code and postcode.

- `fuzzy_match(a, b, threshold=85)`
  - Checks if two short strings are similar enough. Helpful for city/street that tend to vary a bit.

- `compute_location_score(row)`
  - Combines exact (country/postcode) and fuzzy (city/street) into a weighted score; takes the best across candidate locations.

- `fetch_website_content(url, max_chars=3000)`
  - Fetches a site and grabs relevant bits (About/company sections, meta description, main content). Trimmed and cleaned.

- `search_company_info(company_name, retry_count=3)`
  - Runs a DuckDuckGo search with filtering and short backoffs to avoid rate limits. Returns compact snippets with titles/links.

- `extract_domain_from_url(url)`
  - Turns a URL into its core domain (strip protocol, strip www).

- `extract_domains_from_text(text)`
  - Finds every domain mentioned in a chunk of text (usually from DDG results). Returns a set.

- `safe_get_url(row, key)`
  - Safely pulls a field from a pandas row and returns a clean string (no NaN surprises).

- `get_domain_from_urls(urls_dict)`
  - Chooses the best candidate domain: prefer `website_domain`, else derive from `website_url`.

- `build_candidate_urls_dict(row, include_social=False)`
  - Builds a small dict of URLs for the candidate; with `include_social=True` it also adds LinkedIn/Twitter/Facebook for LLM context (not used for domain overlap).

- `compute_domain_overlap(input_web_results, candidate_web_results, candidate_urls)`
  - Extracts domains from Input and Candidate web results, adds Candidate’s official domain, intersects them, filters well-known junk domains (keeps the official domain even if it’s on that list).

- `extract_structured_info(company_name, web_results, existing_urls, other_company_name='')`
  - Makes a short, structured summary: main domain, a couple social links, top domains mentioned, and whether the web text mentions the other company.

- `row_to_prompt(r, input_web_results, candidate_web_results)`
  - Builds a focused prompt for the LLM with both companies’ info and what to consider. Asks for strict JSON only.

- `get_core_name(name)`
  - Removes legal suffixes (Ltd, Inc, GmbH, etc.) so name similarity is about the meaningful parts.

- `main()`
  - Orchestrates everything: loads data; fuzzy+location scoring; writes `good_matches.csv`; for uncertain ones performs searches, runs rules, and if needed, asks the LLM; writes `uncertain_matches_with_verdicts.csv` and appends to `llm_verdicts.txt`.

Inner helpers inside `main()`:
- `compute_best_match(r)`
  - For one input row, scores against candidate name sources and picks the top match + score.
- `save_uncertain_csv()`
  - Dumps an incremental snapshot of uncertain rows plus their rule/LLM verdicts, so you can watch progress during long runs.


