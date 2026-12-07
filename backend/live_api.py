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
) -> Dict[str, Any]:
    """
    Fetch multiple pages of live product reviews from RapidAPI Real-Time Amazon Data.

    Stops early if a subsequent page returns empty or hits a rate limit, keeping
    all reviews collected from earlier pages.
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

    normalized: List[Dict[str, Any]] = []
    seen_texts = set()
    product_title = ""
    total_ratings = None
    pages_fetched = 0
    first_page_error = None

    for page in range(1, max(1, max_pages) + 1):
        params = {
            "asin": asin,
            "country": country,
            "page": str(page),
        }
        try:
            resp = requests.get(endpoint, headers=headers, params=params, timeout=timeout)
        except requests.RequestException as exc:
            if page == 1:
                first_page_error = f"Live API request failed: {exc}"
            break

        if resp.status_code != 200:
            if page == 1:
                first_page_error = f"Live API returned HTTP {resp.status_code}."
            break

        try:
            payload = resp.json()
        except ValueError:
            if page == 1:
                first_page_error = "Live API returned invalid JSON."
            break

        data = payload.get("data") or {}
        if total_ratings is None and data.get("total_ratings") is not None:
            total_ratings = data.get("total_ratings")

        raw_reviews = data.get("reviews") or []
        if not raw_reviews:
            if page == 1:
                first_page_error = f"Live API returned 0 reviews for ASIN {asin} ({country})."
            break

        pages_fetched += 1
        if not product_title:
            product_title = str(raw_reviews[0].get("product_title") or "").strip()

        added_this_page = 0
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
            added_this_page += 1

        # If a page yielded zero new reviews, pagination has reached the end/duplicates
        if added_this_page == 0:
            break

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
        "error": None,
    }
