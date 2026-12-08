"""Live API integration for Real-Time Amazon Data (RapidAPI) with multi-page fetching."""

import re
from typing import Any, Dict, List

import requests

AMAZON_COUNTRY_BY_TLD = {
    "amazon.in": "IN",
    "amazon.co.uk": "UK",
    "amazon.ca": "CA",
    "amazon.de": "DE",
    "amazon.fr": "FR",
    "amazon.es": "ES",
    "amazon.it": "IT",
    "amazon.co.jp": "JP",
    "amazon.com.au": "AU",
    "amazon.ae": "AE",
    "amazon.com.br": "BR",
    "amazon.com.mx": "MX",
    "amazon.sg": "SG",
    "amazon.com": "US",
}

ASIN_RE = re.compile(r"^[A-Z0-9]{10}$", re.IGNORECASE)


def infer_amazon_country(domain: str) -> str:
    """Map an Amazon storefront domain to the RapidAPI country parameter."""
    lower = (domain or "").lower()
    for suffix, code in AMAZON_COUNTRY_BY_TLD.items():
        if lower == suffix or lower.endswith(f".{suffix}"):
            return code
    return "US"


def fetch_live_amazon_reviews(
    parsed_url: Dict[str, Any],
    api_key: str,
    api_host: str = "real-time-amazon-data.p.rapidapi.com",
    max_pages: int = 5,
    timeout: int = 15,
    cookie: str = "",
) -> Dict[str, Any]:
    """
    Fetch live product reviews from RapidAPI Real-Time Amazon Data.

    Tries standard pagination (with optional user-supplied cookie for Page 2+).
    If Amazon's anonymous anti-bot wall blocks Page 2+ (HTTP 403/503), automatically
    falls back within the same API budget to Page-1 multi-slice sampling across
    MOST_RECENT, CRITICAL, and POSITIVE filters using documented API parameters.
    """
    asin = str(parsed_url.get("product_id", "")).strip().upper()
    if not ASIN_RE.match(asin):
        return {
            "ok": False,
            "reviews": [],
            "pages_fetched": 0,
            "error": f"No valid 10-character Amazon ASIN detected in URL (got '{asin}').",
        }

    country = infer_amazon_country(str(parsed_url.get("domain", "")))
    endpoint = f"https://{api_host}/product-reviews"
    headers = {
        "x-rapidapi-key": api_key,
        "x-rapidapi-host": api_host,
    }
    budget = max(1, max_pages)

    normalized: List[Dict[str, Any]] = []
    seen_texts = set()
    product_title = ""
    total_ratings = None
    pages_fetched = 0
    calls_made = 0
    first_page_error = None
    pagination_blocked = False
    sampling_notes: List[str] = ["TOP_REVIEWS"]

    def _run_query(extra_params: Dict[str, str], is_initial: bool = False) -> tuple[bool, int, int]:
        nonlocal product_title, total_ratings, pages_fetched, calls_made, first_page_error
        calls_made += 1
        params: Dict[str, str] = {"asin": asin, "country": country, **extra_params}
        if cookie:
            params["cookie"] = cookie

        try:
            resp = requests.get(endpoint, headers=headers, params=params, timeout=timeout)
        except requests.RequestException as exc:
            if is_initial:
                first_page_error = f"Live API request failed: {exc}"
            return False, 0, 0

        if resp.status_code != 200:
            if is_initial:
                first_page_error = f"Live API returned HTTP {resp.status_code}."
            return False, resp.status_code, 0

        try:
            payload = resp.json()
        except ValueError:
            if is_initial:
                first_page_error = "Live API returned invalid JSON."
            return False, 200, 0

        data = payload.get("data") or {}
        if total_ratings is None and data.get("total_ratings") is not None:
            total_ratings = data.get("total_ratings")

        raw_reviews = data.get("reviews") or []
        if not raw_reviews:
            if is_initial:
                first_page_error = f"Live API returned 0 reviews for ASIN {asin} ({country})."
            return True, 200, 0

        pages_fetched += 1
        if not product_title:
            product_title = str(raw_reviews[0].get("product_title") or "").strip()

        added = 0
        for item in raw_reviews:
            title = str(item.get("review_title") or "").strip()
            comment = str(item.get("review_comment") or "").strip()
            if not comment and not title:
                continue
            full_text = (
                f"{title}. {comment}".strip(". ")
                if title and title not in comment
                else (comment or title)
            )
            if full_text in seen_texts:
                continue
            seen_texts.add(full_text)

            star_raw = item.get("review_star_rating")
            try:
                rating_val = float(str(star_raw).split()[0]) if star_raw is not None else None
            except (ValueError, IndexError):
                rating_val = None

            normalized.append(
                {
                    "platform": "Amazon",
                    "category": parsed_url.get("inferred_category", "General Merchandise"),
                    "product_name": product_title or parsed_url.get("product_name", f"Amazon Product ({asin})"),
                    "product_id": asin,
                    "product_url": parsed_url.get("normalized_url", ""),
                    "rating": rating_val,
                    "original_text": full_text,
                    "source_type": "Live API",
                }
            )
            added += 1
        return True, 200, added

    # Pass 1..N: try standard pagination first
    for page in range(1, budget + 1):
        ok, status_code, added = _run_query({"page": str(page)}, is_initial=(page == 1))
        if page == 1 and not ok:
            break
        if page >= 2 and (not ok or status_code in (403, 503)):
            pagination_blocked = True
            break
        if added == 0:
            break

    # Anti-bot mitigation (#8): if Amazon blocked Page 2+, sample Page 1 across sort & star slices
    if normalized and pagination_blocked and calls_made < budget:
        fallback_slices = [
            ("MOST_RECENT", {"page": "1", "sort_by": "MOST_RECENT"}),
            ("CRITICAL", {"page": "1", "sort_by": "TOP_REVIEWS", "star_rating": "CRITICAL"}),
            ("POSITIVE", {"page": "1", "sort_by": "TOP_REVIEWS", "star_rating": "POSITIVE"}),
        ]
        for label, extra in fallback_slices:
            if calls_made >= budget:
                break
            ok_slice, _, added_slice = _run_query(extra, is_initial=False)
            if ok_slice and added_slice > 0:
                sampling_notes.append(label)

    if not normalized:
        return {
            "ok": False,
            "reviews": [],
            "pages_fetched": pages_fetched,
            "total_ratings": total_ratings,
            "error": first_page_error or "Live API reviews were empty after parsing.",
        }

    return {
        "ok": True,
        "reviews": normalized,
        "product_title": product_title,
        "country": country,
        "pages_fetched": pages_fetched,
        "total_ratings": total_ratings,
        "sampling_slices": sampling_notes,
        "error": None,
    }
