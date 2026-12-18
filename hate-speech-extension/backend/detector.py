"""
LAYER 1: Language Detection
Upgrade: Hinglish-aware pre-pass using a vocabulary of high-frequency
         Roman-script Hindi tokens before falling back to langdetect.

Why: langdetect mis-identifies Roman-script Hindi (Hinglish) as Indonesian,
     Somali, Dutch, etc. because it works on character n-gram statistics —
     a Devanagari-trained Hindi model doesn't fire on ASCII text.
     Consequence: normalize_to_english() was asked to translate 'Indonesian',
     and Groq returned semantically inverted output (confirmed in testing).

Fix: Check a curated vocabulary of unambiguous Hindi Roman tokens first.
     Minimum 2 matches required so normal English words like "yaar" or "hai"
     don't fire alone. If the vocabulary test fires, label it Hindi directly.
     Everything else falls through to langdetect as before.

Tool: langdetect (free, no API, runs locally) for all non-Hinglish languages.
"""

import re
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

# Make detection deterministic
DetectorFactory.seed = 42

# Human-readable language names
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "hi-Latn": "Hindi (Romanized)",
    "ur": "Urdu",
    "ar": "Arabic",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "it": "Italian",
    "tr": "Turkish",
    "bn": "Bengali",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
}

# ─── Hinglish vocabulary pre-pass ─────────────────────────────────────────────
# High-frequency Roman-script Hindi tokens that are unambiguous.
# Split into buckets so the scorer can apply weights.

# Strong signal: grammatical particles, verb stems, pronouns that exist only
# in Hindi/Urdu and don't appear in common English/Indonesian/Somali text.
_HINDI_STRONG = {
    "hai", "hain", "ho", "tha", "thi", "the",        # to-be verbs
    "kar", "karo", "kiya", "karoge", "karunga",       # 'to do' forms
    "nahi", "nhi", "mat",                              # negation
    "mein", "mujhe", "tujhe", "tumhe", "unhe",        # oblique pronouns
    "apna", "apni", "apne",                            # reflexive
    "se", "ke", "ki", "ko",                            # postpositions
    "yaar", "bhai", "dost",                            # address terms
    "aur", "lekin", "kyunki", "isliye",               # conjunctions
    "bahut", "thoda", "zyada", "bilkul",               # adverbs
    "log", "logon", "aadmi", "banda",                  # people nouns
    "kya", "kaisa", "kahan", "kab", "kyun",            # interrogatives
    "desh", "ghar", "paisa",                           # common nouns
    "bol", "bolta", "bolo", "bolunga",                 # 'to speak'
    "maar", "maarenge", "peetega",                     # violence verbs
    "pachtaoge", "pachtaega",                          # regret forms
    "chhod", "chhodo", "chodega",                      # 'to leave'
    "aukat", "ganda", "gandi", "bura", "buri",         # insult-adjacent
    "nikal", "niklo", "nikaalo",                       # 'to remove/get out'
    "seedha", "ulta", "sidha",                          # directional
    "toh", "bhi", "sirf",                              # particles
    "kabhi", "kuch", "sab",                            # quantity words
    "baad", "pehle", "abhi", "kal",                    # time words
    "accha", "acha", "achha",                          # 'good'
    "pasand", "mausam", "chai",                        # neutral Hindi words
}

# Moderate signal: tokens that could appear in English but are common Hindi
_HINDI_MODERATE = {
    "tu", "tum", "aap",          # pronouns (tu/tum can appear in English/Spanish but rarely)
    "ye", "yeh", "woh", "wo",    # demonstratives
    "na", "naa",                 # particle (overloaded)
    "re", "arre", "are",         # exclamatives
    "hi", "ji",                  # emphasis particles
}

_STRONG_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _HINDI_STRONG) + r")\b",
    re.IGNORECASE
)
_MODERATE_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _HINDI_MODERATE) + r")\b",
    re.IGNORECASE
)

# Also catch Devanagari script directly — always Hindi/Urdu
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def _hinglish_score(text: str) -> float:
    """
    Score 0–1 for how likely a text is Roman-script Hindi (Hinglish).
    Strong hit = 1.0 point each, moderate = 0.5 point each.
    Returns score / total_tokens (capped at 1.0).
    Threshold to classify as Hindi: score >= 0.15 AND at least 2 strong hits,
    OR 1 strong + 2 moderate.
    """
    tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if not tokens:
        return 0.0

    strong_hits = len(_STRONG_RE.findall(text))
    moderate_hits = len(_MODERATE_RE.findall(text))

    weighted = strong_hits * 1.0 + moderate_hits * 0.5
    score = weighted / max(len(tokens), 1)

    # Must have enough absolute hits to avoid accidental triggers
    if strong_hits < 2 and not (strong_hits >= 1 and moderate_hits >= 2):
        return 0.0

    return min(score, 1.0)


# ─── Public API ───────────────────────────────────────────────────────────────

def detect_language(text: str) -> dict:
    """
    Detect the language of a text string.

    1. Devanagari script → Hindi directly (no langdetect needed)
    2. Hinglish vocab pre-pass → classify as 'hi-Latn' (Hindi Romanized)
    3. Fall back to langdetect for everything else

    Returns:
        {
            "code":       "hi-Latn",   # ISO 639-1 (or our hi-Latn extension)
            "name":       "Hindi (Romanized)",
            "is_english": False
        }
    """
    if not text or len(text.strip()) < 5:
        return {"code": "en", "name": "English", "is_english": True}

    # ── 1. Devanagari ─────────────────────────────────────────────────────────
    if _DEVANAGARI_RE.search(text):
        return {"code": "hi", "name": "Hindi", "is_english": False}

    # ── 2. Hinglish pre-pass ──────────────────────────────────────────────────
    score = _hinglish_score(text)
    if score >= 0.15:
        return {"code": "hi-Latn", "name": "Hindi (Romanized)", "is_english": False}

    # ── 3. langdetect ─────────────────────────────────────────────────────────
    try:
        code = detect(text)
        name = LANGUAGE_NAMES.get(code, code.upper())
        return {
            "code": code,
            "name": name,
            "is_english": code == "en"
        }
    except LangDetectException:
        return {"code": "unknown", "name": "Unknown", "is_english": True}
