"""Stage 1 URL Analyzer & Stage 6 Neural Clause Aspect-Based Sentiment + Quality Insights."""

import re
from typing import Callable, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "Battery": [
        "battery", "charge", "charging", "charger", "backup", "mah",
        "drain", "draining", "power", "standby", "overheat", "adapter",
        "screen time", "fast charge",
    ],
    "Quality": [
        "quality", "build", "material", "fabric", "finish", "stitching",
        "sound", "audio", "camera", "display", "screen", "clarity",
        "defect", "defective", "damaged", "fake", "genuine", "original",
        "fit", "sizing", "size", "lens", "resolution",
    ],
    "Delivery": [
        "delivery", "deliver", "delivered", "shipping", "shipped", "courier",
        "packaging", "package", "box", "late", "delay", "delayed", "fast",
        "arrived", "dispatch", "on time",
    ],
    "Price": [
        "price", "value", "money", "worth", "cost", "expensive", "cheap",
        "overpriced", "affordable", "budget", "discount", "deal", "refund",
        "value for money", "mrp",
    ],
    "Durability": [
        "durable", "durability", "last", "lasted", "sturdy", "strong",
        "solid", "broke", "broken", "crack", "cracked", "fragile",
        "wear", "tear", "months", "years", "stopped working", "died",
        "flimsy",
    ],
    "Support": [
        "support", "customer care", "service", "warranty", "return",
        "replacement", "replace", "seller", "response", "helpful", "rude",
        "refunded", "exchange", "helpline",
    ],
}

ASPECT_PATTERNS: Dict[str, re.Pattern] = {
    aspect: re.compile(
        r"\b(" + "|".join(re.escape(kw) for kw in keywords) + r")\b",
        re.IGNORECASE,
    )
    for aspect, keywords in ASPECT_KEYWORDS.items()
}
CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;,\n]+|\b(?:but|however|although|though|yet|whereas|while)\b",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[a-z']+")

POSITIVE_LEXICON = {
    "good", "great", "excellent", "amazing", "awesome", "fantastic", "love",
    "loved", "nice", "best", "super", "superb", "smooth", "fast", "clean",
    "worth", "sturdy", "solid", "reliable", "happy", "satisfied", "recommend",
    "recommended", "impressive", "premium", "original", "genuine", "comfortable",
    "bright", "crisp", "perfect", "flawless", "affordable", "helpful", "prompt",
    "durable", "long", "quick", "brilliant", "decent", "fine",
}

NEGATIVE_LEXICON = {
    "bad", "worst", "terrible", "horrible", "awful", "poor", "cheap", "fake",
    "broken", "broke", "damaged", "defective", "defect", "slow", "late",
    "delayed", "drain", "drains", "draining", "overpriced", "waste", "useless",
    "disappointed", "disappointing", "pathetic", "stopped", "dead", "died",
    "rude", "unresponsive", "missing", "duplicate", "scam", "fraud", "cracked",
    "weak", "flimsy", "blurry", "laggy", "overheating", "overheat", "never",
    "not", "no", "dont", "cant", "wont", "didnt", "doesnt", "isnt", "wasnt",
    "hardly", "barely", "return", "refund", "horrendous", "trash", "garbage",
}

NEGATION_TRIGGERS = {
    "not", "no", "never", "neither", "hardly", "barely", "dont", "don't",
    "didnt", "didn't", "doesnt", "doesn't", "isnt", "isn't", "wasnt",
    "wasn't", "wont", "won't", "cant", "can't", "without",
}

PLATFORM_MAP = {
    "flipkart": "Flipkart",
    "myntra": "Myntra",
    "amazon": "Amazon",
    "amzn": "Amazon",
    "meesho": "Meesho",
    "ebay": "eBay",
    "walmart": "Walmart",
    "nykaa": "Nykaa",
    "ajio": "Ajio",
    "tatacliq": "Tata CLiQ",
    "jiomart": "JioMart",
    "snapdeal": "Snapdeal",
    "croma": "Croma",
    "reliancedigital": "Reliance Digital",
    "target": "Target",
    "bestbuy": "Best Buy",
    "etsy": "Etsy",
    "aliexpress": "AliExpress",
    "shopify": "Shopify Store",
}


def extract_aspect_clauses(text: str) -> Dict[str, Dict[str, object]]:
    """Find mentioned aspects and extract their matching sentence clauses."""
    raw = "" if text is None else str(text)
    lower = raw.lower()
    raw_clauses: Optional[List[str]] = None
    extracted: Dict[str, Dict[str, object]] = {}

    for aspect, pattern in ASPECT_PATTERNS.items():
        matched_keywords = pattern.findall(lower)
        if not matched_keywords:
            extracted[aspect] = {
                "mentioned": False,
                "keywords": [],
                "clauses": [],
            }
            continue

        if raw_clauses is None:
            raw_clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(raw) if c.strip()]

        matched_clauses = [c for c in raw_clauses if pattern.search(c)]
        extracted[aspect] = {
            "mentioned": True,
            "keywords": sorted(set(k.lower() for k in matched_keywords))[:4],
            "clauses": matched_clauses,
        }
    return extracted


def analyze_aspect_sentiments(
    text: str,
    overall_sentiment: Optional[str] = None,
    clause_scorer: Optional[Callable[[List[str]], List[float]]] = None,
    precomputed_clause_probs: Optional[Dict[str, float]] = None,
) -> Dict[str, Dict[str, object]]:
    """
    Detect mentioned product aspects and score local clause sentiment.

    Uses Zero-RAM Neural Clause ABSA when `clause_scorer` or
    `precomputed_clause_probs` is provided, falling back to lexicon scoring
    for offline/bulk database seeding.
    """
    extracted = extract_aspect_clauses(text)
    results: Dict[str, Dict[str, object]] = {}

    clause_probs: Dict[str, float] = dict(precomputed_clause_probs or {})
    if clause_scorer is not None and not clause_probs:
        needed: List[str] = []
        for info in extracted.values():
            if info["mentioned"]:
                for c in info["clauses"]:
                    if c not in clause_probs:
                        needed.append(c)
        if needed:
            unique_needed = list(dict.fromkeys(needed))
            scores = clause_scorer(unique_needed)
            for c_txt, p_pos in zip(unique_needed, scores):
                clause_probs[c_txt] = float(p_pos)

    for aspect, info in extracted.items():
        if not info["mentioned"]:
            results[aspect] = {
                "mentioned": False,
                "sentiment": "Not Mentioned",
                "score": 0.0,
                "keywords": [],
                "method": "none",
            }
            continue

        matched_clauses: List[str] = list(info["clauses"])
        if matched_clauses and all(c in clause_probs for c in matched_clauses):
            avg_pos = sum(clause_probs[c] for c in matched_clauses) / len(matched_clauses)
            score = round((avg_pos - 0.5) * 2.0, 2)
            if avg_pos >= 0.55:
                aspect_sentiment = "Positive"
            elif avg_pos <= 0.45:
                aspect_sentiment = "Negative"
            else:
                aspect_sentiment = "Neutral"
            results[aspect] = {
                "mentioned": True,
                "sentiment": aspect_sentiment,
                "score": score,
                "keywords": info["keywords"],
                "method": "neural_clause",
            }
            continue

        pos_hits = 0
        neg_hits = 0
        for clause in matched_clauses:
            tokens = TOKEN_RE.findall(clause.lower())
            for idx, tok in enumerate(tokens):
                prev_window = tokens[max(0, idx - 2) : idx]
                has_negation = any(p in NEGATION_TRIGGERS for p in prev_window)
                if tok in POSITIVE_LEXICON:
                    if has_negation:
                        neg_hits += 1
                    else:
                        pos_hits += 1
                elif tok in NEGATIVE_LEXICON and tok not in NEGATION_TRIGGERS:
                    if has_negation:
                        pos_hits += 1
                    else:
                        neg_hits += 1

        if pos_hits > neg_hits:
            aspect_sentiment = "Positive"
            score = round((pos_hits - neg_hits) / max(1, pos_hits + neg_hits), 2)
        elif neg_hits > pos_hits:
            aspect_sentiment = "Negative"
            score = round(-((neg_hits - pos_hits) / max(1, pos_hits + neg_hits)), 2)
        else:
            if overall_sentiment in ("Positive", "Negative"):
                aspect_sentiment = overall_sentiment
                score = 0.25 if overall_sentiment == "Positive" else -0.25
            else:
                aspect_sentiment = "Neutral"
                score = 0.0

        results[aspect] = {
            "mentioned": True,
            "sentiment": aspect_sentiment,
            "score": score,
            "keywords": info["keywords"],
            "method": "lexicon_fallback",
        }

    return results


def assess_review_quality(text: str) -> Dict[str, object]:
    """
    Detect low-quality, spammy, or gibberish reviews and return a clear badge status.
    """
    raw = "" if text is None else str(text).strip()
    if not raw:
        return {
            "is_low_quality": True,
            "badge": "Empty / Invalid Review",
            "reasons": ["Review text is empty."],
            "quality_score": 0,
        }

    reasons: List[str] = []
    alpha_chars = re.findall(r"[a-zA-Z]", raw)
    words = re.findall(r"[a-zA-Z]+", raw)
    total_chars = len(raw)

    if len(words) < 3 or len(raw) < 10:
        reasons.append("Too short (< 3 meaningful words) for reliable aspect context.")

    if total_chars > 0 and (len(alpha_chars) / total_chars) < 0.45:
        reasons.append("Excessive symbols, numbers, or non-alphabetic noise.")

    if re.search(r"(.)\1{4,}", raw.lower()):
        reasons.append("Repeated character spam detected (e.g., 'aaaaa').")

    if words:
        unique_ratio = len(set(w.lower() for w in words)) / len(words)
        if len(words) >= 6 and unique_ratio < 0.4:
            reasons.append("Highly repetitive wording detected.")

        # Detect consonant-mash gibberish (words >= 7 chars without vowels)
        no_vowel_long = [
            w for w in words if len(w) >= 6 and not re.search(r"[aeiouy]", w.lower())
        ]
        # Detect keyboard-mash / random consonant clusters
        weird_clusters = [
            w for w in words if len(w) >= 7 and re.search(r"[bcdfghjklmnpqrstvwxyz]{5,}", w.lower())
        ]
        if no_vowel_long or weird_clusters:
            reasons.append("Possible gibberish or random keyboard characters detected.")

    is_low_quality = len(reasons) > 0
    quality_score = max(10, 100 - len(reasons) * 30) if is_low_quality else 96

    return {
        "is_low_quality": is_low_quality,
        "badge": "Low-Quality / Gibberish Warning" if is_low_quality else "Verified Text Quality",
        "reasons": reasons,
        "quality_score": quality_score,
    }


def detect_rating_mismatch(
    rating: Optional[float],
    sentiment: str,
    confidence: float,
    aspects: Optional[Dict[str, Dict[str, object]]] = None,
) -> Dict[str, object]:
    """
    Detect contradictions between numeric star ratings and NLP-predicted sentiment,
    plus isolate courier-only low ratings where product quality itself was praised.
    """
    if rating is None:
        return {
            "has_rating": False,
            "is_mismatch": False,
            "mismatch_type": "none",
            "note": "",
        }
    try:
        stars = float(rating)
    except (TypeError, ValueError):
        return {
            "has_rating": False,
            "is_mismatch": False,
            "mismatch_type": "none",
            "note": "",
        }

    aspects_map = aspects or {}
    delivery_sent = str((aspects_map.get("Delivery") or {}).get("sentiment", "Not Mentioned"))
    quality_sent = str((aspects_map.get("Quality") or {}).get("sentiment", "Not Mentioned"))

    if stars <= 2.0 and delivery_sent == "Negative" and quality_sent == "Positive":
        return {
            "has_rating": True,
            "is_mismatch": True,
            "mismatch_type": "logistics_only",
            "note": "Logistics Issue Only (Product Quality Positive)",
        }

    if stars >= 4.0 and sentiment == "Negative" and confidence >= 65.0:
        return {
            "has_rating": True,
            "is_mismatch": True,
            "mismatch_type": "high_star_negative_text",
            "note": f"Rating-Text Mismatch ({stars:.1f}★ Rating vs Negative Review Text)",
        }

    if stars <= 2.0 and sentiment == "Positive" and confidence >= 65.0:
        return {
            "has_rating": True,
            "is_mismatch": True,
            "mismatch_type": "low_star_positive_text",
            "note": f"Rating-Text Mismatch ({stars:.1f}★ Rating vs Positive Review Text)",
        }

    return {
        "has_rating": True,
        "is_mismatch": False,
        "mismatch_type": "aligned",
        "note": "",
    }


def parse_ecommerce_url(url: str) -> Dict[str, object]:
    """
    Universal E-Commerce Product URL analyzer.

    Accepts any valid http/https product URL from Flipkart, Myntra, Amazon,
    Meesho, eBay, Walmart, or any online store and extracts platform,
    product ID/slug, and clean title without fabricating live reviews.
    """
    raw_url = (url or "").strip()
    if not raw_url:
        raise ValueError("Please enter a valid http/https product URL.")

    parsed = urlparse(raw_url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL must start with http:// or https:// and include a valid domain.")

    hostname = parsed.netloc.lower()
    if hostname.startswith("www."):
        hostname = hostname[4:]
    domain_parts = hostname.split(".")

    platform = None
    for part in domain_parts:
        clean_part = re.sub(r"[^a-z0-9]", "", part)
        if clean_part in PLATFORM_MAP:
            platform = PLATFORM_MAP[clean_part]
            break

    if not platform:
        # Use primary domain label for any custom store (e.g., target.com -> Target, store.xyz -> Store)
        base_label = domain_parts[-2] if len(domain_parts) >= 2 else domain_parts[0]
        platform = base_label.replace("-", " ").title()

    path = unquote(parsed.path or "")
    segments = [seg for seg in path.split("/") if seg]
    query_params = parse_qs(parsed.query)

    product_id = None
    # Amazon ASIN
    asin_match = re.search(r"/(?:dp|gp/product|product)/([A-Z0-9]{8,12})", path, re.IGNORECASE)
    if asin_match:
        product_id = asin_match.group(1).upper()

    # Flipkart pid or /p/itm...
    if not product_id and "pid" in query_params and query_params["pid"]:
        product_id = query_params["pid"][0]
    if not product_id:
        fk_match = re.search(r"/(itm[a-zA-Z0-9]+)", path)
        if fk_match:
            product_id = fk_match.group(1)

    # eBay /itm/12345 or Myntra /.../1234567/buy or Walmart /ip/.../123456
    if not product_id:
        for seg in reversed(segments):
            if seg.lower() in ("buy", "p", "dp", "itm", "ip", "product", "reviews"):
                continue
            if re.match(r"^[A-Za-z0-9_-]{4,40}$", seg):
                product_id = seg
                break

    if not product_id:
        product_id = "SKU-GENERIC"

    # Derive readable product name from slug segments
    slug_candidates = [
        seg
        for seg in segments
        if seg.lower() not in ("p", "dp", "gp", "product", "itm", "ip", "buy", "reviews", "s")
        and seg != product_id
        and not re.match(r"^[0-9]+$", seg)
        and not re.match(r"^itm[a-zA-Z0-9]+$", seg)
        and not re.match(r"^[A-Z0-9]{10}$", seg)
    ]

    if slug_candidates:
        best_slug = max(slug_candidates, key=len)
        clean_title = re.sub(r"[-_+]+", " ", best_slug)
        clean_title = re.sub(r"\s+", " ", clean_title).strip().title()
        if len(clean_title) > 72:
            clean_title = clean_title[:72].rsplit(" ", 1)[0]
    else:
        clean_title = f"{platform} Product ({product_id})"

    # Infer rough product category from URL text to match relevant demo records if uncached
    url_lower = f"{path} {clean_title}".lower()
    if any(k in url_lower for k in ("phone", "earbud", "headphone", "watch", "laptop", "speaker", "charger", "powerbank", "tv", "camera", "mobile", "tablet")):
        category = "Electronics"
    elif any(k in url_lower for k in ("shirt", "kurta", "dress", "jeans", "shoe", "sneaker", "jacket", "saree", "tshirt", "hoodie", "bag")):
        category = "Fashion"
    elif any(k in url_lower for k in ("mixer", "kettle", "vacuum", "blender", "bottle", "lamp", "chair", "mattress", "kitchen", "appliance")):
        category = "Home & Appliances"
    else:
        category = "General Merchandise"

    return {
        "normalized_url": raw_url,
        "domain": hostname,
        "platform": platform,
        "product_id": product_id,
        "product_name": clean_title,
        "inferred_category": category,
    }
