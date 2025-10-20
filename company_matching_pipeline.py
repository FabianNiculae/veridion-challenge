"""
Company Matching System with LLM Verification as fallback

Author: Theodor-Fabian Niculae
Description: Two-step company matching pipeline:
    1. Fuzzy matching on company names and locations with weighted scoring
       to identify obvious matches by comparing each input company data
       against the 5 possible candidate csv entries.
    2. For cases where the total score falls below a given threshold, a
       Large Language Model (LLM) with web search Retrieval-Augmented
       Generation (RAG) is used as a fallback to handle harder cases and
       determine if the companies match or not.
       This is done by using DuckDuckGo search (via ddgs library, no API
       key needed for easier testing) to find company information on the
       web, then using the LLM to determine if the companies match based
       on company names and website content found through web search or
       that can be already present in the csv.

       Before asking the LLM, I run simple but strong rule-based checks to
       avoid hallucinations (give our tiny model size for testing purposes) and keep things fast/interpretable:
         - Rule 1: mutual cross-mentions in web results (A mentions B and B mentions A)
         - Rule 2: domain overlap between input and candidate (with junk domains filtered,
                   but always keeping the official CSV domain)
         - Rule 3: similar core names (legal suffixes stripped) PLUS at least one cross-mention
       Only if none of these rules apply do I fall back to the LLM.
Date: October 2025
"""

# Standard library imports
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

# Third-party imports
import numpy as np
import pandas as pd
import requests
import torch
from bs4 import BeautifulSoup, Tag
from ddgs import DDGS
from rapidfuzz import fuzz
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

# Suppress transformers warnings about generation parameters
transformers.logging.set_verbosity_error()


# CONFIGURATION

# Presales data sample available in the data folder
CSV_PATH = Path(__file__).parent / 'data' / 'presales_data_sample.csv'

# Model configuration
# Run on GPU if available, otherwise run on CPU (longer execution time)
DEVICE = 'cuda' if torch.cuda.is_available() else (
    'mps' if getattr(torch.backends, 'mps', None)
    and torch.backends.mps.is_available() else 'cpu'
)
# This is the model that will be used for the llm verification.
# I have used Qwen2.5-0.5B-Instruct as it was one of the only decent
# models available on huggingface for text generation that could run
# on the 8GB of ram laptop that I have with me at the moment.
# This is only for testing purposes and proof of concept as it is too
# small and can hallucinate sometimes on longer tokens/prompts.

MODEL_NAME = 'Qwen/Qwen2.5-0.5B-Instruct'

# Matching thresholds
# Name score threshold for uncertain matches
UNCERTAIN_NAME_THRESH = 0.85
UNCERTAIN_LOC_THRESH = 0.50
# None = process all uncertain matches (for debugging set to small number)
MAX_PER_RUN = None

# Scoring weights: name score is weighted more heavily than location score
# as company names are more important than location. Most companies can have
# subsidiaries, so name score is more important than location score.
NAME_WEIGHT = 0.75
LOCATION_WEIGHT = 0.25

# Location field weights (sum to 1.0) for location scoring
LOC_WEIGHTS = {
    'country_code': 0.30,
    'country': 0.20,
    'city': 0.20,
    'postcode': 0.20,
    'street': 0.05,
    'street_number': 0.05,
}

# Output configuration
LLM_OUTPUT_FILE = "llm_verdicts.txt"
GOOD_MATCHES_CSV = "good_matches.csv"
UNCERTAIN_MATCHES_CSV = "uncertain_matches_with_verdicts.csv"

# Helper function to normalize text for comparison
def normalize_text(value: Optional[str]) -> str:
    """
    Normalize text for comparison:
    - Handle None/NaN by returning empty string
    - Convert to lowercase
    - Replace punctuation between alphanumeric characters with a space
    - Remove all other punctuation
    - Collapse multiple spaces into single spaces
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ''
    s = str(value)
    out_chars: list[str] = []
    n = len(s)
    for pos, ch in enumerate(s):
        if ch.isalnum():
            out_chars.append(ch.lower())
        elif ch.isspace():
            out_chars.append(' ')
        else:
            prev_is_alnum = pos > 0 and s[pos-1].isalnum()
            next_is_alnum = pos < n - 1 and s[pos+1].isalnum()
            if prev_is_alnum and next_is_alnum:
                out_chars.append(' ')
    normalized = ''.join(out_chars)
    normalized = ' '.join(normalized.split())
    return normalized


def split_names(value: Optional[str]) -> list[str]:
    """Split multi-name cells using '|' as separator.
    Keep non-empty, stripped unique order-preserving
    Useful for candidates legal names column and locations column
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value)
    seen = set()
    names: list[str] = []
    for part in (p.strip() for p in text.split('|')):
        if part and part not in seen:
            seen.add(part)
            names.append(part)
    return names


def parse_locations(value) -> list[dict[str, str]]:
    """
    Parse the 'locations' field into structured components per entry.
    Expected pattern per entry: Country Code, Country, Region, City, Postcode, Street, StreetNumber
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    entries = [p.strip() for p in str(value).split('|') if p.strip()]
    results: list[dict[str, str]] = []
    for entry in entries:
        parts = [p.strip() for p in entry.split(',')]
        while len(parts) < 7:
            parts.append('')
        results.append({
            'country_code': parts[0] if len(parts) > 0 else '',
            'country': parts[1] if len(parts) > 1 else '',
            'region': parts[2] if len(parts) > 2 else '',
            'city': parts[3] if len(parts) > 3 else '',
            'postcode': parts[4] if len(parts) > 4 else '',
            'street': parts[5] if len(parts) > 5 else '',
            'street_number': parts[6] if len(parts) > 6 else '',
        })
    return results


def exact_equal(a: Any, b: Any) -> bool:
    """Exact compare helper (trim only, no normalization)."""
    if a is None or b is None:
        return False
    return str(a).strip() == str(b).strip()


def fuzzy_match(a: Any, b: Any, threshold: int = 85) -> bool:
    """
    Using a simple fuzzy matching ratio to compare the similarity between
    two strings for small variations in the data.
    Returns True if similarity ratio >= threshold (I set it to 85 as it is
    a good balance between false positives and false negatives).
    Useful for fields like city, street, street_number that may have
    variations.
    """
    if a is None or b is None:
        return False
    a_str = str(a).strip()
    b_str = str(b).strip()
    if not a_str or not b_str:
        return False
    return fuzz.ratio(a_str, b_str) >= threshold


def compute_location_score(row: Any) -> float:
    """Compute best location score across all entries in locations."""
    if 'locations' not in row or pd.isna(row['locations']):
        return 0.0
    locs = parse_locations(row['locations'])
    if not locs:
        return 0.0
    in_cc = row.get('input_main_country_code', '')
    in_country = row.get('input_main_country', '')
    in_city = row.get('input_main_city', '')
    in_postcode = row.get('input_main_postcode', '')
    in_street = row.get('input_main_street', '')
    in_street_no = row.get('input_main_street_number', '')
    best = 0.0
    for loc in locs:
        score = 0.0
        # Use exact matching for country_code, country, and postcode
        # (standardized fields) after inspection of the data.
        if exact_equal(loc['country_code'], in_cc):
            score += LOC_WEIGHTS['country_code']
        if exact_equal(loc['country'], in_country):
            score += LOC_WEIGHTS['country']
        if exact_equal(loc['postcode'], in_postcode):
            score += LOC_WEIGHTS['postcode']
        # Use fuzzy matching for city, street, and street_number
        # (fields with variations) as they may have variations in the data.
        if fuzzy_match(loc['city'], in_city):
            score += LOC_WEIGHTS['city']
        if fuzzy_match(loc['street'], in_street):
            score += LOC_WEIGHTS['street']
        if fuzzy_match(loc['street_number'], in_street_no):
            score += LOC_WEIGHTS['street_number']
        if score > best:
            best = score
    return best


def fetch_website_content(url: str, max_chars: int = 3000) -> str:
    """
    Scrapes company website and extracts relevant text content.
    Prioritizes about/company sections and meta descriptions for better
    company information.

    Returns cleaned text limited to max_chars, or error message if fetch
    fails.
    """
    try:
        if not url or url in ['nan', 'None', '']:
            return ""

        if not url.startswith('http'):
            url = 'https://' + url

        print(f"    Fetching website: {url}")

        # Mimic browser request to avoid being blocked by anti-bot protection
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                         'AppleWebKit/537.36'
        }
        response = requests.get(
            url, headers=headers, timeout=10, allow_redirects=True
        )
        response.raise_for_status()
        #parse raw HTML into a navigable tree

        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove noise: scripts, styles, navigation, and footer elements
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        sections = []

        # Priority 1: Look for About/Company sections
        # (most relevant for company matching)
        for selector in ['about', 'about-us', 'company',
                        'who-we-are', 'our-company']:
            section = soup.find(
                ['div', 'section'],
                class_=lambda x, s=selector: x and s in x.lower()
            )
            if section:
                sections.append(
                    section.get_text(separator=' ', strip=True)[:800]
                )

        # Priority 2: Extract meta description (usually contains company summary)
        meta = soup.find('meta', attrs={'name': 'description'})
        if isinstance(meta, Tag) and meta.get('content'):
            sections.append(f"Meta: {meta['content']}")

        # Priority 3: Get main page content as fallback
        content = soup.find('main') or soup.find('article') or soup.find('body')
        if content:
            text = ' '.join(content.get_text(separator=' ', strip=True).split())
            sections.append(text[:1500])

        # Combine all sections and limit total length
        result = ' | '.join(sections)[:max_chars]
        return result if result else "No useful content extracted"

    except requests.exceptions.Timeout:
        return "Website fetch timeout"
    except requests.exceptions.RequestException as e:
        return f"Website fetch error: {str(e)[:100]}"
    except (AttributeError, ValueError, UnicodeDecodeError) as e:
        return f"Error parsing website: {str(e)[:100]}"


def search_company_info(company_name: str, retry_count: int = 3) -> str:
    """Search DuckDuckGo for company information and return relevant snippets."""
    for attempt in range(retry_count):
        try:
            # Normalize company name for better search results
            # Remove parentheses (regional info), replace & with 'and', remove dots
            # Trade-off: This may lose some precision
            # (e.g., "B.M.G. CORPORATION LTD." becomes "BMG CORPORATION LTD")
            # but significantly improves match rate by reducing search fragmentation
            clean_name = (company_name.replace('(', '').replace(')', '')
                         .replace(' & ', ' and ').replace('.', '').strip())

            # Strip common legal suffixes from the end to focus on core company name
            # Only removing trailing suffixes to avoid breaking names like
            # Example: "BMG CORPORATION LTD" becomes "BMG CORPORATION" (LTD removed)
            # Common suffixes can add unwanted noise in the search results
            legal_terms = ['LIMITED', 'LTD', 'INC', 'CORPORATION', 'CORP',
                          'LLC', 'PRIVATE', 'PUBLIC', 'PLC', 'AB', 'PTY']
            clean_upper = clean_name.upper()
            for term in legal_terms:
                if clean_upper.endswith(' ' + term):
                    clean_name = clean_name[:-(len(term) + 1)].strip()
                    break

            # Use quotes for exact phrase matching + add "company website" context
            # (I've also tried different variations including the country name but
            # then more unwanted results were returned with random search results
            # from those countries)
            query = f'"{clean_name}" company website'

            print(f"  Query: {query}")

            # Add delay to avoid rate limiting
            if attempt > 0:
                wait_time = 6
                print(f"  Retrying in {wait_time}s due to rate limit...")
                time.sleep(wait_time)

            # Search with DuckDuckGo - get more results to filter from
            with DDGS() as ddgs:
                results = list(ddgs.text(
                    query, max_results=8, region='wt-wt', safesearch='off'
                ))

            if not results:
                return "No web results found."

            # Blacklist of junk domains (DuckDuckGo is not perfect by any means
            # and sometimes returns junk domains) to always exclude
            # (there are still many junk domains that are not in this list, but
            # this is a good starting point to filter out the most obvious ones
            # that appeared during testing)
            junk_domains = [
                'zhidao.baidu.com', 'baidu.com', 'zhihu.com',
                'chiebukuro.yahoo.co.jp', 'yahoo.co.jp',
                'stackoverflow.com', 'github.com',
                'wikipedia.org', 'wikihow.com',
                'youtube.com', 'reddit.com',
                'quora.com', 'answers.com'
            ]

            # First pass: remove blacklisted domains
            clean_results = []
            for result in results:
                href = result.get('href', '').lower()
                if not any(junk in href for junk in junk_domains):
                    clean_results.append(result)

            # If we filtered out everything, retry with a simpler query
            if not clean_results:
                print("All results were junk domains, retrying with simpler query...")
                query_simple = f'"{clean_name}"'
                print(f"  Retry query: {query_simple}")

                with DDGS() as ddgs:
                    results = list(ddgs.text(
                        query_simple, max_results=8,
                        region='wt-wt', safesearch='off'
                    ))

                # Filter again
                clean_results = []
                for result in results:
                    href = result.get('href', '').lower()
                    if not any(junk in href for junk in junk_domains):
                        clean_results.append(result)

                if not clean_results:
                    return "No relevant results found (all were junk domains)."

            # Extract significant words for filtering (lowercase everything)
            name_lower = clean_name.lower()
            common_words = ['step', 'media', 'network', 'group', 'solutions',
                           'services', 'systems', 'international', 'global',
                           'consulting', 'company']

            # Get significant words (3+ chars, not common words, not numbers)
            name_words = []
            for word in name_lower.split():
                if (len(word) >= 3 and word not in common_words
                        and not word.isdigit()):
                    name_words.append(word)

            # Filter results: match ≥2 significant words anywhere in title/body/URL
            filtered_results = []
            for result in clean_results:
                title = result.get('title', '').lower()
                body = result.get('body', '').lower()
                href = result.get('href', '').lower()
                combined = title + ' ' + body + ' ' + href

                # Count how many significant words appear
                matches = sum(1 for word in name_words if word in combined)

                # Always require at least 2 significant word matches
                if matches >= 2:
                    filtered_results.append(result)

                if len(filtered_results) >= 3:
                    break

            # If no filtered results, take first 3 from clean results
            if not filtered_results:
                filtered_results = clean_results[:3]

            # Format results
            snippets = []
            for i, result in enumerate(filtered_results[:3], 1):
                title = result.get('title', '')
                body = result.get('body', '')
                href = result.get('href', '')
                snippets.append(f"[{i}] {title}\n    {href}\n    {body[:300]}")

            # Delay between searches to avoid rate limiting
            time.sleep(3)
            return '\n'.join(snippets)

        except (RuntimeError, ConnectionError, TimeoutError, OSError) as e:
            error_msg = str(e)
            if 'Ratelimit' in error_msg or '202' in error_msg or 'RuntimeError' in error_msg:
                if attempt < retry_count - 1:
                    continue
                else:
                    return "Rate limited or connection error - skipping web search"
            else:
                return f"Search error: {error_msg}"

    return "Search failed after retries"


def extract_domain_from_url(url: str) -> str:
    """Extract main domain from URL (e.g., 'https://www.mnet.com.pk/' -> 'mnet.com.pk'), in case our
    entry doesn t have a value for the website_domain column."""
    if not url or url in ['nan', 'None', '']:
        return ''
    # Remove protocol
    domain = url.replace('https://', '').replace('http://', '')
    # Get first part (before /)
    domain = domain.split('/')[0]
    # Remove www.
    domain = domain.replace('www.', '')
    return domain.lower()


def extract_domains_from_text(text: str) -> set:
    """
    Extract all domains mentioned in web results from DuckDuckGo search
    results. Attention: This is not a perfect solution as it may extract
    domains that are not the main domain, but sometimes was better and more
    accurate than letting the small llm analyze the website content (for
    proof of concept purposes).
    """
    domains = set()
    # Find URLs in text
    url_pattern = r'https?://([^\s/]+)'
    matches = re.findall(url_pattern, text)
    for match in matches:
        domain = match.replace('www.', '').lower()
        domains.add(domain)
    return domains


def safe_get_url(row: Any, key: str) -> str:
    """Safely extract URL from row, handling NaN values."""
    #from the urls from csv
    val = row.get(key, '')
    if pd.isna(val):
        return ''
    return str(val).strip()


def get_domain_from_urls(urls_dict: dict) -> str:
    """
    Extract domain from URLs dictionary with smart fallback logic.
    Wrapper function that prefers website_domain if available, otherwise uses
    extract_domain_from_url() to parse website_url from the urls from csv.

    Args:
        urls_dict: Dictionary with 'website_domain' and/or 'website_url' keys

    Returns:
        Lowercase domain string or empty string if not found
    """
    domain_raw = urls_dict.get('website_domain', '')
    if domain_raw and domain_raw not in ['nan', 'None', '']:
        return domain_raw.lower()
    else:
        return extract_domain_from_url(urls_dict.get('website_url', ''))


def build_candidate_urls_dict(row: Any, include_social: bool = False) -> dict:
    """
    Build dictionary of candidate URLs from row.

    Args:
        row: DataFrame row containing URL fields
        include_social: If True, includes social media URLs (linkedin, facebook, twitter).

    Returns:
        Dictionary with website_url, website_domain, and optionally social media URLs
    """
    urls = {
        'website_url': safe_get_url(row, 'website_url'),
        'website_domain': safe_get_url(row, 'website_domain'),
    }

    if include_social:
        urls.update({
            'linkedin_url': safe_get_url(row, 'linkedin_url'),
            'facebook_url': safe_get_url(row, 'facebook_url'),
            'twitter_url': safe_get_url(row, 'twitter_url'),
        })

    return urls


def compute_domain_overlap(input_web_results: str, candidate_web_results: str,
                          candidate_urls: dict) -> set:
    """
    Compute overlapping domains between input and candidate companies.

    Filters out common junk domains (news sites, directories, social media) that cause
    false positives when unrelated companies are mentioned on the same site.

    NOTE: Social media URLs are filtered out HERE for rule-based matching, but they ARE
    passed to the LLM as contextual information (see row_to_prompt() function). The LLM
    can use social media URLs as supporting evidence without triggering false positives,
    while the rule-based system would incorrectly match all companies that share the same
    social platform (e.g., linkedin.com).

    Args:
        input_web_results: Web search results for input company
        candidate_web_results: Web search results for candidate company
        candidate_urls: Dictionary containing website_url and website_domain

    Returns:
        Set of overlapping domains (exact string matches), excluding known junk domains
    """
    # Minimal blacklist of most common junk domains that cause false positives
    # These are sites where multiple unrelated companies appear in articles/listings
    # (e.g., news sites like Bloomberg, business directories like Crunchbase)
    common_junk_domains = {
        'linkedin.com', 'facebook.com', 'twitter.com', 'x.com',
        'youtube.com', 'instagram.com', 'tiktok.com',
        'wikipedia.org', 'wikiwand.com', 'wikidata.org',
        'bloomberg.com', 'reuters.com', 'forbes.com',
        'crunchbase.com', 'dnb.com', 'zoominfo.com',
    }

    # Extract domains from input web results
    input_domains = extract_domains_from_text(input_web_results)

    # Extract domains from candidate web results
    candidate_web_domains = extract_domains_from_text(candidate_web_results)

    # Get candidate's primary domain from CSV (this is authoritative, always trust it)
    candidate_domain = get_domain_from_urls(candidate_urls)

    # Combine all candidate domains
    all_candidate_domains = candidate_web_domains.copy()
    if candidate_domain:
        all_candidate_domains.add(candidate_domain)

    # Find overlap
    overlap = input_domains & all_candidate_domains

    # Filter out only the most obvious junk domains (unless it's the official candidate domain)
    filtered_overlap = {
        d for d in overlap
        if d not in common_junk_domains or d == candidate_domain
    }

    return filtered_overlap


def extract_structured_info(
        company_name: str, web_results: str, existing_urls: dict,
        other_company_name: str = '') -> str:
    """Extract structured company information from web results and existing CSV data."""
    # The authoritative domain from CSV fields (website_domain or derived from website_url).
    # Up to two social URLs (LinkedIn/Facebook/Twitter) if present.
    # Up to two “found domains” extracted from the web results (plus the main domain).
    # A note if the web results mention the other company’s name (cross-mention).
    # A brief sentence if parent/subsidiary/group relationships are detected in the web text.
    # Start with existing data from CSV
    info_parts = []

    # Get domain using helper function
    main_domain = get_domain_from_urls(existing_urls)

    if main_domain:
        info_parts.append(f"Domain: {main_domain}")

    # Add social media URLs if present (useful context for LLM)
    social_urls = []
    for key in ['linkedin_url', 'facebook_url', 'twitter_url']:
        url = existing_urls.get(key, '').strip()
        if url and url not in ['nan', 'None', '']:
            social_urls.append(url)

    if social_urls:
        info_parts.append(f"Social media: {', '.join(social_urls[:2])}")  # Show max 2

    # Extract domains from web results
    web_domains = extract_domains_from_text(web_results) if web_results else set()
    if web_domains and main_domain:
        web_domains.add(main_domain)

    if web_domains:
        # Show top 2 most relevant domains
        relevant_domains = sorted(list(web_domains))[:2]
        info_parts.append(f"Found domains: {', '.join(relevant_domains)}")

    # Check if the OTHER company name appears in THIS company's web results
    if other_company_name and web_results:
        # Normalize for comparison
        other_normalized = other_company_name.lower().replace('.', '').replace(',', '')
        web_normalized = web_results.lower()

        # Check for mentions
        if other_normalized[:15] in web_normalized:  # Check first 15 chars of other company name
            info_parts.append(f"MENTIONS '{other_company_name}' in web results")

    # Look for parent/subsidiary keywords and extract relevant snippets
    if web_results and "No web results" not in web_results and "Rate limited" not in web_results:
        web_lower = web_results.lower()

        # Look for parent company mentions
        keywords = ['parent', 'subsidiary', 'group', 'part of', 'owned by', 'operates through']
        for keyword in keywords:
            if keyword in web_lower:
                # Find sentence containing the keyword
                sentences = web_results.split('.')
                for sentence in sentences:
                    if keyword in sentence.lower() and len(sentence.strip()) > 10:
                        info_parts.append(f"Note: {sentence.strip()[:200]}")
                        break
                break

    return '\n'.join(info_parts) if info_parts else f"Company: {company_name} (no additional info)"


def row_to_prompt(r: Any, input_web_results: str = '', candidate_web_results: str = '') -> str:
    """Generate LLM prompt for comparing two companies."""
    input_name = r.get('input_company_name', '')
    candidate_name = r.get('best_row_match_name', '')

    # Build candidate URLs dictionary (include social media for LLM context)
    # Social media URLs are included here as supporting evidence for the LLM, but excluded
    # from rule-based domain matching (see compute_domain_overlap) to avoid false positives
    candidate_urls_with_social = build_candidate_urls_dict(r, include_social=True)

    # Structure information for both companies
    # (pass other company name to check for cross-mentions)
    input_info = extract_structured_info(
        input_name, input_web_results, {},
        other_company_name=candidate_name
    )
    candidate_info = extract_structured_info(
        candidate_name, candidate_web_results, candidate_urls_with_social,
        other_company_name=input_name
    )

    # Best promt that worked better than many other that I tried,
    # still maybe not the best one
    prompt = (
        f"""Compare these two companies. Are they the same entity or part of the same corporate group?

Company A: {input_name}
Company B: {candidate_name}

Company A info:
{input_info}

Company B info:
{candidate_info}

Consider these signals (weigh ALL evidence, not just one factor):
- Matching domains suggest same company
- Cross-mentions suggest relationship or same entity
- Parent/subsidiary keywords indicate corporate group
- Minor name differences (Ltd, AS, Inc) are normal
- Different core business names suggest different companies
- Companies can have offices in multiple countries

Output ONLY this JSON:
{{
  "same_company": "yes" or "no",
  "confidence": 0-100,
  "reason": "brief reason"
}}"""
    )
    return prompt


def get_core_name(name: str) -> str:
    """Extract core company name without legal suffixes."""
    #  For Rule 3: If core names are similar (after stripping legal suffixes) 
    name_upper = name.upper()
    # Remove common legal terms
    legal_terms = [
        ' LIMITED', ' LTD', ' INC', ' CORPORATION', ' CORP', ' LLC', ' AS', ' A/S', ' PTE', ' PTY',
        ' AB', ' SA', ' PRIVATE', ' PUBLIC', ' PLC', ' CO', ' GMBH', ' SRL', ' BV', ' NV',
        ' OY', ' SPOLKA', ' SDN', ' BHD'
    ]
    for term in legal_terms:
        if term in name_upper:
            name_upper = name_upper.replace(term, ' ')
    # Clean up
    name_upper = ' '.join(name_upper.split())
    return name_upper.strip()


# Main function


def main() -> None:
    """Main execution function."""
    # Load data
    df = pd.read_csv(CSV_PATH)
    print(f'Rows: {len(df):,}  Columns: {len(df.columns)}')

    # Check required columns
    if 'input_row_key' not in df.columns or 'input_company_name' not in df.columns:
        raise KeyError('Required columns input_row_key and input_company_name are missing')

    # Compute name scores and find best matched name/column
    def compute_best_match(r: Any) -> tuple:
        """Find best matching name and score for a row."""
        norm_input = normalize_text(str(r['input_company_name']))

        candidates = [
            (fuzz.token_set_ratio(norm_input, normalize_text(c)), c, 'company_name')
            for c in ([str(r['company_name']).strip()] if pd.notna(r['company_name']) else [])
        ] + [
            (fuzz.token_set_ratio(norm_input, normalize_text(n)), n, 'company_legal_names')
            for n in split_names(r['company_legal_names'])
        ] + [
            (fuzz.token_set_ratio(norm_input, normalize_text(n)), n,
             'company_commercial_names')
            for n in split_names(r['company_commercial_names'])
        ]

        return (max(candidates, key=lambda t: t[0])
                if candidates else (0, '', ''))

    scored_df = df.copy()
    best_name_info = df.apply(
        compute_best_match, axis=1, result_type='expand'
    )
    best_name_info.columns = pd.Index(
        ['_tmp_score_pct', 'best_row_match_name', 'best_row_match_col']
    )
    scored_df = pd.concat([scored_df, best_name_info], axis=1)
    scored_df['name_score'] = scored_df['_tmp_score_pct'] / 100.0
    scored_df.drop(columns=['_tmp_score_pct'], inplace=True)

    # Compute location and total scores
    scored_df['location_score'] = df.apply(compute_location_score, axis=1)
    scored_df['total_score'] = (
        NAME_WEIGHT * scored_df['name_score']
        + LOCATION_WEIGHT * scored_df['location_score']
    )

    # Get best match per group
    best_idx = (
        scored_df
        .sort_values(
            ['input_row_key', 'total_score'],
            ascending=[True, False]
        )
        .groupby('input_row_key', as_index=False)
        .head(1)
        .index
    )

    cols_for_llm = [
        'input_row_key', 'input_company_name', 'veridion_id',
        'company_name', 'company_legal_names', 'company_commercial_names',
        'best_row_match_name', 'best_row_match_col',
        'name_score', 'location_score', 'total_score',
        # input_* fields expected by the prompt (from input record)
        'input_main_country', 'input_main_country_code',
        'input_main_region', 'input_main_city', 'input_main_postcode',
        'input_main_street', 'input_main_street_number',
        # main_* fields expected by the prompt (from candidate record)
        'main_country', 'main_country_code', 'main_region',
        'main_city', 'main_postcode', 'main_street', 'main_street_number',
        # optional grounding fields
        'website_url', 'website_domain', 'facebook_url', 'twitter_url',
        'instagram_url', 'linkedin_url', 'youtube_url', 'tiktok_url',
        'short_description',
    ]
    existing_cols_llm = [c for c in cols_for_llm if c in scored_df.columns]
    best_matches_df = (
        scored_df.loc[best_idx, existing_cols_llm]
        .sort_values('input_row_key')
        .reset_index(drop=True)
    )

    # Collect uncertain rows
    uncertain = best_matches_df[
        (best_matches_df.get('name_score', 1.0) < UNCERTAIN_NAME_THRESH) |
        (best_matches_df.get('location_score', 1.0) < UNCERTAIN_LOC_THRESH)
    ].copy()

    # Collect good matches (those that passed thresholds)
    good_matches = best_matches_df[
        (best_matches_df.get('name_score', 1.0) >= UNCERTAIN_NAME_THRESH) &
        (best_matches_df.get('location_score', 1.0) >= UNCERTAIN_LOC_THRESH)
    ].copy()

    # Save good matches to CSV
    if not good_matches.empty:
        # Merge with original CSV to get all columns
        good_matches_full = df.merge(
            good_matches[
                [
                    'input_row_key', 'veridion_id',
                    'name_score', 'location_score', 'total_score',
                    'best_row_match_name', 'best_row_match_col',
                ]
            ],
            on=['input_row_key', 'veridion_id'],
            how='inner'
        )
        good_matches_full.to_csv(GOOD_MATCHES_CSV, index=False)
        print(f'\nSaved {len(good_matches_full)} good matches to {GOOD_MATCHES_CSV}')
    else:
        print('\nNo good matches found.')

    if uncertain.empty:
        print('\nNo uncertain matches based on configured thresholds.')
        return

    # Load model
    device_obj = torch.device(DEVICE)
    print(f'\nUsing device: {DEVICE}')
    print(f"Loading {MODEL_NAME} model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    llm_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    llm_model = llm_model.to(device_obj)  # type: ignore[arg-type]
    print("Model loaded successfully!")

    # Process uncertain matches
    num_comparisons = 0
    total_to_process = len(uncertain) if MAX_PER_RUN is None else min(len(uncertain), MAX_PER_RUN)

    # Dictionary to store verdicts by original index
    verdicts_dict: dict[int, dict[str, str]] = {}

    # Helper function to save uncertain matches CSV incrementally
    def save_uncertain_csv() -> None:
        """Save uncertain matches with verdicts to CSV."""
        if verdicts_dict:
            # Create a copy of uncertain to avoid modifying original
            uncertain_with_verdicts = uncertain.copy()

            # Add verdict columns
            uncertain_with_verdicts['verdict'] = uncertain_with_verdicts.index.map(
                lambda idx: verdicts_dict.get(idx, {}).get('verdict', 'Not processed')
            )
            uncertain_with_verdicts['verdict_type'] = uncertain_with_verdicts.index.map(
                lambda idx: verdicts_dict.get(idx, {}).get('verdict_type', 'N/A')
            )

            # Merge with original CSV to get all columns
            uncertain_full = df.merge(
                uncertain_with_verdicts[['input_row_key', 'veridion_id', 'name_score', 
                                        'location_score', 'total_score', 'best_row_match_name', 
                                        'best_row_match_col', 'verdict', 'verdict_type']],
                on=['input_row_key', 'veridion_id'],
                how='inner'
            )
            
            uncertain_full.to_csv(UNCERTAIN_MATCHES_CSV, index=False)
            print(f'    [Saved progress: {len(verdicts_dict)} verdicts to {UNCERTAIN_MATCHES_CSV}]')

    # Open the output file in append mode
    with open(LLM_OUTPUT_FILE, "a", encoding="utf-8") as f:
        for idx, (original_idx, r) in enumerate(uncertain.iterrows()):
            if MAX_PER_RUN is not None and idx >= MAX_PER_RUN:
                break

            num_comparisons += 1

            # Perform web search for BOTH companies (RAG)
            input_name = r.get('input_company_name', '')
            input_country = r.get('input_main_country', '')
            candidate_name = r.get('best_row_match_name', '')
            candidate_country = r.get('main_country', '')

            print(
                f"\n[{num_comparisons}/{total_to_process}] "
                f"Row {original_idx} - Comparing:"
            )
            print(f"  Input: {input_name} ({input_country})")
            print(f"  Candidate: {candidate_name} ({candidate_country})")

            # Get candidate website using helper function
            candidate_website = safe_get_url(r, 'website_url')
            if not candidate_website:
                candidate_website = safe_get_url(r, 'website_domain')

            # STRATEGY:
            # 1. For CANDIDATE: Fetch actual website (we have URL from
            #    CSV) + DDG search
            # 2. For INPUT: DDG search (we don't have website URL) so 
            # we only search based on the name using search_company_info function

            print("  Searching INPUT company...")
            input_web_results = search_company_info(input_name)
            print(f"\n  INPUT WEB RESULTS:\n{input_web_results}\n")

            print("  Fetching CANDIDATE website + searching...")
            candidate_website_content = ""
            if (candidate_website
                    and candidate_website not in ['nan', 'None', '']):
                candidate_website_content = fetch_website_content(
                    candidate_website
                )
                print(
                    "  Website content: "
                    f"{candidate_website_content[:200]}...\n"
                )

            candidate_search_results = search_company_info(
                candidate_name
            )

            # Combine candidate info: website content + search results
            candidate_web_results = ""
            content_lower = candidate_website_content.lower()
            if (candidate_website_content and "error" not in content_lower
                    and "timeout" not in content_lower):
                candidate_web_results = (
                    f"Website content:\n{candidate_website_content}\n\n"
                    f"Search results:\n{candidate_search_results}"
                )
            else:
                candidate_web_results = candidate_search_results

            print(
                "\n  Candidate combined info:\n"
                f"{candidate_web_results[:500]}...\n"
            )

            # RULE-BASED PRE-CHECK: Handle obvious cases before LLM
            # Build candidate URLs using helper function
            candidate_urls = build_candidate_urls_dict(r)

            # Compute domain overlap using helper function to
            # for rule 2
            domain_overlap = compute_domain_overlap(
                input_web_results,
                candidate_web_results,
                candidate_urls
            )

            # Check for cross-mentions based on the candidate first 15 chars
            # in the input web results for rule 1
            input_mentions_candidate = (
                candidate_name.lower().replace('.', '')[:15]
                in input_web_results.lower()
            )
            candidate_mentions_input = (
                input_name.lower().replace('.', '')[:15]
                in candidate_web_results.lower()
            )

            # Check if company names share significant parts
            input_core = get_core_name(input_name)
            candidate_core = get_core_name(candidate_name)

            # Check for similar core names
            # (one contains the other or very similar)
            names_similar = (
                (input_core in candidate_core
                 or candidate_core in input_core)
                if len(input_core) > 5 and len(candidate_core) > 5
                else False
            )

            # Rule-based decision system (Pre-LLM checks)
            # These deterministic rules analyze web search results and CSV data to catch
            # obvious matches BEFORE asking the LLM, which is crucial for small models
            # like Qwen2.5-0.5B-Instruct.
            #
            # What each rule uses:
            # - Rule 1: Web search text (checks if company names mention each other)
            # - Rule 2: Domains extracted from web results + CSV website columns
            # - Rule 3: Company names from CSV + web search text (cross-mentions)

            # Rule 1: Both mention each other = SAME COMPANY
            if input_mentions_candidate and candidate_mentions_input:
                verdict_line = (
                    "Yes - Both companies mention each other in web "
                    "results (RULE-BASED)"
                )
                verdict_type = "RULE-BASED"
                print(
                    "\n  Rule-based decision: Both mention each other "
                    "-> YES"
                )

            # Rule 2: Domain overlap = SAME COMPANY
            elif domain_overlap:
                domains_str = ', '.join(sorted(domain_overlap))
                verdict_line = (
                    f"Yes - Same domains found: {domains_str} (RULE-BASED)"
                )
                verdict_type = "RULE-BASED"
                print(
                    "\n  Rule-based decision: Domain overlap "
                    f"({domains_str}) → YES"
                )

            # Rule 3: Core names match and one mentions the other
            elif (names_similar
                  and (input_mentions_candidate
                       or candidate_mentions_input)):
                verdict_line = (
                    "Yes - Similar names and cross-mention detected "
                    "(RULE-BASED)"
                )
                verdict_type = "RULE-BASED"
                print(
                    "\n  Rule-based decision: Similar core names + "
                    "mention -> YES"
                )

            # OTHERWISE: Ask the LLM
            else:
                verdict_type = "LLM"
                print(
                    "\n  No clear rule match - Asking the large "
                    "language model..."
                )

                # Pass separate web results to prompt builder
                prompt = row_to_prompt(
                    r, input_web_results, candidate_web_results
                )

                user_msg = {"role": "user", "content": prompt}
                # type: ignore[attr-defined]
                enc = tokenizer.apply_chat_template(
                    [user_msg],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors='pt',
                )
                # Ensure only tensors are moved to device
                inputs = {
                    k: (v.to(device_obj)
                        if hasattr(v, 'to') else v)
                    for k, v in enc.items()
                }

                outputs = llm_model.generate(  # type: ignore[arg-type]
                    **inputs, max_new_tokens=150, do_sample=False,
                    repetition_penalty=1.2
                )
                gen = tokenizer.decode(  # type: ignore[attr-defined]
                    outputs[0][inputs["input_ids"].shape[-1]:],
                    skip_special_tokens=True
                ).strip()

                # Clean up the response - remove special tokens
                gen = (gen.replace('<|im_end|>', '')
                       .replace('<|endoftext|>', '').strip())

                # Extract JSON safely
                try:
                    json_match = re.search(
                        r'\{.*\}', gen, re.DOTALL
                    )
                    if not json_match:
                        raise ValueError("No JSON found in response")
                    json_text = json_match.group()
                    result = json.loads(json_text)

                    same_company = result.get('same_company', 'no')
                    confidence = result.get('confidence', 0)
                    reason = result.get(
                        'reason', 'No reason provided'
                    )

                    # Handle yes/no
                    # (also handle true/false for compatibility)
                    if isinstance(same_company, bool):
                        verdict = "Yes" if same_company else "No"
                    else:
                        verdict = (
                            "Yes"
                            if str(same_company).lower()
                               in ['yes', 'true']
                            else "No"
                        )

                    verdict_line = (
                        f"{verdict} - {reason} "
                        f"(confidence: {confidence}%)"
                    )

                except (json.JSONDecodeError, KeyError,
                        AttributeError, TypeError):
                    # Fallback: JSON parsing or structure errors
                    verdict_line = "No - Unable to parse JSON response"

            print(f"   Verdict: {verdict_line}")

            # Store verdict for CSV export
            verdicts_dict[original_idx] = {
                'verdict': verdict_line,
                'verdict_type': verdict_type
            }

            # Save verdict to text file with row number and company names
            output_line = (
                f"Row {original_idx} | INPUT: {input_name} | "
                f"CANDIDATE: {candidate_name} | {verdict_line}\n"
            )
            f.write(output_line)
            f.flush()  # Ensure it's written immediately

            # Save CSV incrementally every 5 verdicts
            if len(verdicts_dict) % 5 == 0:
                save_uncertain_csv()

            # Add delay between matches to avoid rate limiting
            if MAX_PER_RUN is None or idx < MAX_PER_RUN - 1:
                time.sleep(2)

    print(
        f"\nCompleted {num_comparisons} comparisons. "
        f"Results saved to {LLM_OUTPUT_FILE}"
    )

    # Final save of uncertain matches with verdicts to CSV
    if verdicts_dict:
        save_uncertain_csv()
        print(
            '\nFinal save: '
            f"{len(verdicts_dict)} uncertain matches with verdicts saved to "
            f"{UNCERTAIN_MATCHES_CSV}"
        )


if __name__ == "__main__":
    main()
