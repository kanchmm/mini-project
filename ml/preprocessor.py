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
    3. Lowercase and normalize contractions (e.g., don't -> dont).
    4. Remove symbols, punctuation, and digits.
    5. Remove English stopwords (preserving negation words).
    6. Apply Porter stemming.
    """
    original_text = "" if text is None else str(text)
    step_unescaped = html.unescape(original_text)
    step_no_html = HTML_TAG_RE.sub(" ", step_unescaped)
    step_no_url = URL_RE.sub(" ", step_no_html)
    step_lower = step_no_url.lower().replace("'", "")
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
