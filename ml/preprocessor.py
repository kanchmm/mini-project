"""Stage 2: Text Pre-processing Pipeline with NLTK + offline-safe fallbacks."""

from functools import lru_cache
import html
import re
from typing import Dict, List

# Negation tokens are preserved because removing them flips sentiment polarity.
NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "dont",
    "doesnt",
    "didnt",
    "isnt",
    "arent",
    "wasnt",
    "werent",
    "wont",
    "wouldnt",
    "shouldnt",
    "couldnt",
    "cant",
    "cannot",
    "havent",
    "hasnt",
    "hadnt",
}

FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "should", "now", "d", "ll", "m", "o", "re", "ve",
    "y", "also", "get", "got", "one", "two", "really", "much", "would",
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
WHITESPACE_RE = re.compile(r"\s+")
# Collapse 3+ consecutive identical letters: keep double for [eo] (e.g. goooood -> good, sweeeet -> sweet), single for others (baddd -> bad)
ELONGATED_EO_RE = re.compile(r"([eoEO])\1{2,}")
ELONGATED_OTHER_RE = re.compile(r"([a-df-np-zA-DF-NP-Z])\1{2,}")

# Zero-RAM Normalization Map for Code-Mixed Hinglish, E-Commerce Shorthand, and Common Typos
SLANG_TYPO_MAP: Dict[str, str] = {
    # Negative Hinglish / Indian code-mixed review phrases
    "paisa barbad": "waste of money",
    "paisa barbaad": "waste of money",
    "paise barbad": "waste of money",
    "paise barbaad": "waste of money",
    "behad kharab": "very bad",
    "bahut kharab": "very bad",
    "bahut bekar": "very useless bad",
    "bekar hai": "is useless bad",
    "bakwas hai": "is nonsense terrible",
    "ghatiya hai": "is terrible cheap",
    "mat kharidna": "do not buy",
    "mat lena": "do not buy",
    "mat lo": "do not buy",
    "bakwas": "nonsense terrible",
    "bakwaas": "nonsense terrible",
    "bekar": "useless bad",
    "bekaar": "useless bad",
    "ghatiya": "terrible cheap",
    "ghatia": "terrible cheap",
    "kharab": "bad defective",
    "kharaab": "bad defective",
    "nakli": "fake counterfeit",
    "naqli": "fake counterfeit",
    "farzi": "fake scam",
    "wahiyat": "awful pathetic",
    "wahiyaat": "awful pathetic",
    "faltu": "useless waste",
    "faaltu": "useless waste",
    "raddi": "rubbish useless",
    "kachra": "trash garbage",
    "dhoka": "scam cheated",
    "nahi": "not",
    "nhi": "not",
    # Positive Hinglish / Indian code-mixed review phrases
    "paisa vasool": "worth the money",
    "paisa wasool": "worth the money",
    "paise vasool": "worth the money",
    "paisa wasul": "worth the money",
    "bahut accha": "very good",
    "bahut achha": "very good",
    "bahut badhiya": "very good",
    "accha hai": "is good",
    "achha hai": "is good",
    "mast hai": "is awesome great",
    "kharid lo": "buy it good",
    "le lo": "buy it good",
    "zabardast": "awesome fantastic",
    "jabardast": "awesome fantastic",
    "shandar": "superb wonderful",
    "shaandaar": "superb wonderful",
    "lajawab": "excellent superb",
    "laajawab": "excellent superb",
    "jhakkas": "awesome great",
    "jhakas": "awesome great",
    "badhiya": "great good",
    "badiya": "great good",
    "badiyaa": "great good",
    "damdar": "powerful solid",
    "kadak": "superb crisp",
    "accha": "good nice",
    "achha": "good nice",
    "acha": "good nice",
    "mast": "awesome great",
    "asli": "genuine authentic",
    "sahi": "good right",
    # E-commerce shorthand, SMS slang, and frequent customer typos
    "disppointed": "disappointed",
    "disapointed": "disappointed",
    "disppointing": "disappointing",
    "disapointing": "disappointing",
    "qualitiy": "quality",
    "qualty": "quality",
    "recieved": "received",
    "recvd": "received",
    "rcvd": "received",
    "recd": "received",
    "delvry": "delivery",
    "dlvry": "delivery",
    "delivry": "delivery",
    "delevry": "delivery",
    "btry": "battery",
    "batry": "battery",
    "batery": "battery",
    "qlty": "quality",
    "prdct": "product",
    "prodct": "product",
    "defctv": "defective",
    "defct": "defective",
    "dmgd": "damaged",
    "pckg": "package",
    "packg": "package",
    "pkg": "package",
    "wrkng": "working",
    "sprt": "support",
    "awsm": "awesome",
    "awsome": "awesome",
    "awsum": "awesome",
    "osm": "awesome",
    "wrost": "worst",
    "wrst": "worst",
    "worste": "worst",
    "gr8": "great",
    "graet": "great",
    "grt": "great",
    "gud": "good",
    "gudd": "good",
    "nyc": "nice",
    "nyce": "nice",
    "luv": "love",
    "soo": "so",
    "vry": "very",
    "wrth": "worth",
    "expnsv": "expensive",
    "bcz": "because",
    "coz": "because",
    "cuz": "because",
    "nvr": "never",
    "dnt": "dont",
    "cnt": "cant",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "thnx": "thanks",
}

SLANG_TYPO_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(SLANG_TYPO_MAP, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def normalize_slang_and_typos(text: str) -> str:
    """
    Normalize elongated characters, Hinglish code-mixed phrases, and e-commerce
    slang/typos into clean English cues for Stage 2 & DistilBERT tokenization.
    """
    raw = "" if text is None else str(text)
    if not raw.strip():
        return raw
    collapsed = ELONGATED_EO_RE.sub(r"\1\1", raw)
    collapsed = ELONGATED_OTHER_RE.sub(r"\1", collapsed)
    normalized = SLANG_TYPO_RE.sub(
        lambda m: SLANG_TYPO_MAP.get(m.group(0).lower(), m.group(0)),
        collapsed,
    )
    return WHITESPACE_RE.sub(" ", normalized).strip()


def _load_stopwords() -> tuple[set[str], str]:
    try:
        from nltk.corpus import stopwords  # type: ignore

        words = set(stopwords.words("english")) - NEGATION_WORDS
        return words, "nltk_stopwords"
    except Exception:
        return FALLBACK_STOPWORDS - NEGATION_WORDS, "builtin_fallback_stopwords"


def _load_stemmer():
    try:
        from nltk.stem import PorterStemmer  # type: ignore

        stemmer = PorterStemmer()
        return stemmer.stem, "nltk_porter_stemmer"
    except Exception:

        def _fallback_stem(token: str) -> str:
            if len(token) <= 4:
                return token
            for suffix in ("ingly", "edly", "iness", "ation", "ments", "ness", "ment", "able", "ible", "ing", "ied", "ies", "ed", "ly", "es", "s"):
                if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                    return token[: -len(suffix)]
            return token

        return _fallback_stem, "builtin_porter_fallback"


STOPWORDS_SET, STOPWORD_ENGINE = _load_stopwords()
_RAW_STEM_FN, STEMMER_ENGINE = _load_stemmer()
STEM_FN = lru_cache(maxsize=65536)(_RAW_STEM_FN)


def clean_and_preprocess(text: str) -> Dict[str, object]:
    """
    Run Stage 2 preprocessing while keeping the original text untouched.

    Steps:
    1. Unescape HTML entities and strip HTML tags.
    2. Remove URLs.
    3. Normalize Hinglish phrases, slang, elongated letters, and common typos.
    4. Lowercase and normalize contractions (e.g., don't -> dont).
    5. Remove symbols, punctuation, and digits.
    6. Remove English stopwords (preserving negation words).
    7. Apply Porter stemming.
    """
    original_text = "" if text is None else str(text)
    step_unescaped = html.unescape(original_text)
    step_no_html = HTML_TAG_RE.sub(" ", step_unescaped)
    step_no_url = URL_RE.sub(" ", step_no_html)
    normalized_text = normalize_slang_and_typos(step_no_url)
    step_lower = normalized_text.lower().replace("'", "")
    step_alpha = NON_ALPHA_RE.sub(" ", step_lower)
    step_normalized = WHITESPACE_RE.sub(" ", step_alpha).strip()

    raw_tokens = step_normalized.split() if step_normalized else []
    filtered_tokens: List[str] = [
        tok for tok in raw_tokens if tok not in STOPWORDS_SET and len(tok) > 1
    ]
    stemmed_tokens: List[str] = [STEM_FN(tok) for tok in filtered_tokens]
    cleaned_text = " ".join(stemmed_tokens)

    return {
        "original_text": original_text,
        "normalized_text": normalized_text if normalized_text else original_text,
        "slang_normalized": normalized_text.strip() != original_text.strip(),
        "cleaned_text": cleaned_text,
        "raw_token_count": len(raw_tokens),
        "filtered_token_count": len(filtered_tokens),
        "tokens": stemmed_tokens,
        "engines": {
            "stopwords": STOPWORD_ENGINE,
            "stemmer": STEMMER_ENGINE,
        },
    }


def preprocess_text(text: str) -> str:
    """Return only the cleaned, stemmed string for vectorized ML pipelines."""
    return str(clean_and_preprocess(text)["cleaned_text"])
