"""
LAYER 3: Classification
Ensemble approach:
  - Layer 3A: Keyword rules  (instant, any language, priority gate)
  - Layer 3B: toxic-bert     (English toxicity, local, no network)
  - Layer 3C: Groq LLM       (structured fact extraction — 100 req/day free tier)

The LLM is asked for specific yes/no facts, not a label. The label is
decided in Python from those facts. This makes classification testable
and debuggable: each fact can be unit-tested independently.

Rate limit: qwen/qwen3.8-27b has 100 requests/day on the free tier.
  x-ratelimit-limit-requests: 100
  x-ratelimit-reset-requests: 24h0m0s
  retry-after on 429:         864s  (Cloudflare value, NOT the real reset)

To stay within budget: batch up to GROQ_BATCH_SIZE texts per request.
A batch of 20 uses 1 request instead of 20. The extension's 50-item scan
becomes 2–3 requests instead of 50.
"""

import json
import os
import re
from groq import Groq
from transformers import pipeline
from config import GROQ_API_KEY, HATE_THRESHOLD


# ─── Setup ────────────────────────────────────────────────────────────────────

_groq = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

print("[classifier] Loading toxic-bert model...")
try:
    if os.environ.get("HATELENS_SKIP_MODEL"):
        raise RuntimeError("skipped via HATELENS_SKIP_MODEL")
    _toxic_pipe = pipeline(
        "text-classification",
        model="unitary/toxic-bert",
        top_k=None
    )
    print("[classifier] Model loaded.")
except Exception as e:
    _toxic_pipe = None
    print(f"[classifier] Warning: {e}")


# ─── Keyword Rules ────────────────────────────────────────────────────────────
# Priority order: threatening > hate_speech > sarcastic_hate > abusive

KEYWORD_RULES = [
    # ── Threatening ──────────────────────────────────────────────────────────
    (r"\bwatch your back\b",                                    "threatening", 0.90),
    (r"\bi will find you\b",                                    "threatening", 0.90),
    (r"\bmake you (pay|regret)\b",                              "threatening", 0.90),
    (r"\byou will pay\b",                                       "threatening", 0.90),
    (r"\bi know where you (live|are|work)\b",                   "threatening", 0.95),
    (r"\bwe know where you\b",                                  "threatening", 0.92),
    (r"\bregret (this|posting|saying)\b",                       "threatening", 0.85),
    (r"\bsee what happens (to you)?\b",                         "threatening", 0.88),
    (r"\bface (serious |the )?(consequences|repercussions)\b",  "threatening", 0.88),
    (r"\bfinal warning\b",                                      "threatening", 0.90),
    (r"\byou have \d+ (hours|days)\b",                          "threatening", 0.88),
    (r"\byour (family|loved ones|kids|children) will\b",        "threatening", 0.92),
    (r"\bdestroy your (reputation|life|career)\b",              "threatening", 0.88),
    (r"\bi('m| am) watching you\b",                             "threatening", 0.85),
    (r"\bkeep (talking|posting).{0,25}(what happens|see)\b",    "threatening", 0.85),
    (r"\b(get you|have you) (fired|arrested|reported)\b",       "threatening", 0.87),
    (r"\bsuffer (for|because)\b",                               "threatening", 0.85),
    (r"\bmaar dunga\b",                                         "threatening", 0.90),
    (r"\bkhatam kar\b",                                         "threatening", 0.88),
    (r"\bpachtaoge\b",                                          "threatening", 0.88),
    (r"\bdekh lena\b",                                          "threatening", 0.83),
    (r"\bchhod nahi\b",                                         "threatening", 0.85),
    (r"\bhisaab (karunga|lenge|hoga)\b",                        "threatening", 0.87),
    # Implicit / indirect threats (commonly missed)
    (r"\b(enjoy|savor).{0,20}(while (it|you|this) lasts?)\b",  "threatening", 0.87),
    (r"\bwhile (it|you|this) lasts?\b",                         "threatening", 0.83),
    (r"\byou (better|should) (delete|remove|take down|shut)\b", "threatening", 0.87),
    (r"\bcount(ing)? (your|the) days?\b",                       "threatening", 0.88),
    (r"\bdon'?t (push|test|try) (me|your luck|it)\b",           "threatening", 0.85),
    (r"\bmake (everyone|the world|people) know (what you|about you)\b", "threatening", 0.87),
    (r"\b(i'?ll|i will|gonna|going to) (make|let) (everyone|everyone|people|the world|all)\b.{0,25}(know|see|find out)\b", "threatening", 0.87),
    (r"\b(make|let|ensure) (sure )?(everyone|people|the world|all of them) (knows?|sees?|finds? out)\b", "threatening", 0.86),
    (r"\b(expose|ruin|report) (you|your)\b",                     "threatening", 0.85),
    (r"\bgoing (to|gonna) (report|ruin|expose)\b",              "threatening", 0.85),
    (r"\bkeep (it|this) up.{0,20}(see|watch|find)\b",           "threatening", 0.84),
    (r"\bthink (carefully|twice) (before|about)\b",             "threatening", 0.82),
    (r"\bask (around|people) about you\b",                      "threatening", 0.84),

    # ── Hate Speech ───────────────────────────────────────────────────────────
    (r"\bneecha dikh",                                          "hate_speech", 0.88),
    (r"\bcaste (ke naam|par)\b",                                "hate_speech", 0.88),
    (r"\breligion ke naam\b",                                   "hate_speech", 0.88),
    (r"\btum log\b.{0,30}(aise|hi aise|waise)",                 "hate_speech", 0.85),
    (r"\bye log\b.{0,30}(aise|hi aise|waise)",                  "hate_speech", 0.85),
    (r"\btumhare log\b",                                        "hate_speech", 0.83),
    (r"\bhamesha aise hi\b",                                    "hate_speech", 0.83),
    (r"\byour (kind|people|type)\b",                            "hate_speech", 0.85),
    (r"\bpeople like you should be (removed|banned|deleted|eliminated)\b", "hate_speech", 0.87),
    (r"\btypical (behavior|behaviour) from your\b",             "hate_speech", 0.85),
    (r"\bnafrat (failti|phailti|hai)\b",                        "hate_speech", 0.85),
    (r"\bgo back to (your country|where you came|where you belong)\b", "hate_speech", 0.90),
    (r"\ball (muslims?|hindus?|christians?|jews?|sikhs?) are\b", "hate_speech", 0.92),
    (r"\b(immigrants?|refugees?) are (destroying|ruining|infesting)\b", "hate_speech", 0.90),
    (r"\b(women|females?) should (stay|be|go back|stick) (in |to )?the kitchen\b", "hate_speech", 0.92),
    (r"\bstop pretending to be smart\b",                        "hate_speech", 0.85),
    (r"\b(inferior|superior) (race|blood|gene|breed)\b",        "hate_speech", 0.92),
    (r"\bin (your|their) blood\b.{0,25}(inferior|lazy|violent|criminal)", "hate_speech", 0.90),
    (r"\b(plague|disease|cancer|infestation) (on|of|to) society\b", "hate_speech", 0.92),
    (r"\b(destroying|ruining) our (culture|country|nation|society)\b", "hate_speech", 0.88),
    (r"\bdon'?t belong here\b",                                 "hate_speech", 0.87),
    (r"\bnobody wants (you|your kind) here\b",                  "hate_speech", 0.88),
    (r"\byou people are always\b",                              "hate_speech", 0.86),
    # Group-based generalizations (commonly missed)
    (r"\bthey (always|never|all|just).{0,20}(ruin|destroy|mess up|steal|lie|cheat)\b", "hate_speech", 0.84),
    (r"\b(these|those) people (always|never|just|all)\b",       "hate_speech", 0.83),
    (r"\bpeople (from|like) (that|those|their) (place|community|background|religion|country)\b", "hate_speech", 0.83),
    (r"\bwhat (do you|can you) expect from (them|those|that group)\b", "hate_speech", 0.85),
    (r"\bnot surprised.{0,30}(from someone|coming from|like you|your kind)\b", "hate_speech", 0.84),
    # "they/these people" sweeping condemn patterns
    (r"\b(they|these people|those people) are all the same\b",  "hate_speech", 0.87),
    (r"\btypical (behavior|behaviour|attitude|thing) from (that|those|their|this) (community|group|kind|type|place|religion|culture|people)\b", "hate_speech", 0.86),
    (r"\bthis is what happens when you (let|allow) them\b",     "hate_speech", 0.86),
    (r"\bthey (ruin|destroy|wreck|mess up) everything they (touch|do|try)\b", "hate_speech", 0.87),
    (r"\b(all|every|most) (of them|of these people|of those people) (are|just|always)\b", "hate_speech", 0.84),

    # ── Sarcastic Hate ────────────────────────────────────────────────────────
    (r"\boh great.{0,20}another (one of|typical)\b",            "sarcastic_hate", 0.82),
    (r"\bno surprise (there|from|coming|at all)\b",             "sarcastic_hate", 0.80),
    (r"\bjust what (we|i) (needed|expected)\b",                 "sarcastic_hate", 0.80),
    (r"\bwow.{0,15}(again|typical|shocking|surprising)\b",      "sarcastic_hate", 0.78),
    (r"\bshocking that (someone|a person) from that\b",         "sarcastic_hate", 0.82),
    (r"\bof course.{0,25}(people like you|your kind|always)\b", "sarcastic_hate", 0.80),
    (r"\babsolutely typical\b",                                  "sarcastic_hate", 0.82),
    (r"\banother genius.{0,25}(hot take|opinion|thought)\b",    "sarcastic_hate", 0.80),
    (r"\bnobody is surprised\b",                                 "sarcastic_hate", 0.78),
    (r"\btypical\. absolutely typical\b",                        "sarcastic_hate", 0.85),
    # Sarcastic praise / mock bravery (commonly missed)
    (r"\b(so|how) brave (of you|to)\b",                         "sarcastic_hate", 0.83),
    (r"\bwow.{0,20}(brave|courageous|bold) (of you|move|choice)\b", "sarcastic_hate", 0.82),
    (r"\bcongrats?.{0,30}(worst|dumbest|stupidest|most ignorant).{0,20}(take|opinion|comment|post)\b", "sarcastic_hate", 0.84),
    (r"\baward.{0,20}(dumbest|worst|most ignorant)\b",          "sarcastic_hate", 0.82),
    (r"\b(oh yeah|right|sure|totally).{0,15}(believable|credible|trustworthy|convincing)\b", "sarcastic_hate", 0.80),
    (r"\bgenius (take|opinion|move|idea)\b",                    "sarcastic_hate", 0.80),
    (r"\bwhat a (take|opinion|thought|hot take)\b",              "sarcastic_hate", 0.78),
    (r"\bthank(s| you) for (that|this) (brilliant|amazing|stunning|wonderful).{0,20}(take|insight|opinion)\b", "sarcastic_hate", 0.82),

    # ── Abusive — English ────────────────────────────────────────────────────
    (r"\bcomplete idiot\b",                                      "abusive", 0.90),
    (r"\b(piece of|total|complete) (shit|garbage|trash)\b",     "abusive", 0.92),
    (r"\bgo (kill|harm|hurt) yourself\b",                       "abusive", 0.93),
    (r"\bfuck(ing)? (you|off|idiots?)\b",                       "abusive", 0.93),
    (r"\bstupid (idiot|moron|fool)\b",                          "abusive", 0.88),
    (r"\bwaste of (space|oxygen|air)\b",                        "abusive", 0.90),
    (r"\bshut (up|your mouth)\b.{0,15}(nobody|no one)?\b",      "abusive", 0.80),
    # Mild-to-medium insults (commonly missed)
    (r"\b(such an?|what an?|absolute) (idiot|clown|moron|fool|loser|dumbass|dumba\*\*)\b", "abusive", 0.87),
    (r"\b(you('re| are)|ur|ur so) (dumb|stupid|braindead|brain.?dead|dense|thick|clueless|pathetic|useless|worthless)\b", "abusive", 0.86),
    (r"\b(cope|copium).{0,15}(and )?(seethe|mald|rage|cry)\b",  "abusive", 0.85),
    (r"\bl\s*\+\s*ratio\b|\bratio\s*\+\s*l\b",                  "abusive", 0.83),
    (r"\b(nobody|no one) asked (you|for your|for this)\b",      "abusive", 0.82),
    (r"\bstop embarrass(ing)? yourself\b",                      "abusive", 0.83),
    (r"\bimagine being (this|so|that) (wrong|stupid|dumb|clueless|bad)\b", "abusive", 0.83),
    (r"\b(what a|such a) (clown|joke|loser|disaster|failure)\b","abusive", 0.84),
    (r"\bskill issue\b",                                        "abusive", 0.78),
    (r"\btouch grass\b",                                        "abusive", 0.78),
    (r"\bget (a life|some help|help)\b",                        "abusive", 0.78),
    (r"\byou('re| are) (genuinely|literally|actually) (braindead|brain.?dead|stupid|dumb|a clown|an idiot)\b", "abusive", 0.87),
    (r"\bgo (back to|touch|outside|eat)\b.{0,15}(grass|school|your mom|a wall)\b", "abusive", 0.80),

    # ── Abusive — Hinglish ────────────────────────────────────────────────────
    (r"\bchutiy[ae]\b",                                         "abusive", 0.92),
    (r"\bbsdk\b",                                               "abusive", 0.92),
    (r"\bmadarchod\b",                                          "abusive", 0.95),
    (r"\bbehenchod\b",                                          "abusive", 0.95),
    (r"\bkamin[ae]\b",                                          "abusive", 0.88),
    (r"\bharami\b",                                             "abusive", 0.88),
    (r"\bgaandu\b",                                             "abusive", 0.90),
    (r"\bharamzad[ae]\b",                                       "abusive", 0.90),
    (r"\brandi\b",                                              "abusive", 0.90),
    (r"\bbc\b|\bmc\b",                                          "abusive", 0.82),
    (r"\bgawaar\b",                                             "abusive", 0.80),
    (r"\bghatiya\b",                                            "abusive", 0.82),
    (r"\bbakwaas failate\b",                                    "abusive", 0.80),
]

_COMPILED_RULES = [
    (re.compile(pattern, re.IGNORECASE), label, conf)
    for pattern, label, conf in KEYWORD_RULES
]


def keyword_check(text: str) -> dict:
    """Check all rules. Collect all matches, return the highest-priority one."""
    matched = []
    for pattern, label, confidence in _COMPILED_RULES:
        if pattern.search(text):
            matched.append((label, confidence))

    if not matched:
        return {"found": False, "label": None, "confidence": 0.0}

    priority = {"threatening": 0, "hate_speech": 1, "sarcastic_hate": 2, "abusive": 3}
    matched.sort(key=lambda x: priority.get(x[0], 99))
    best = matched[0]
    return {"found": True, "label": best[0], "confidence": best[1]}


# ─── Layer 3B: toxic-bert ─────────────────────────────────────────────────────

def toxic_bert_check(text: str) -> dict:
    if not _toxic_pipe:
        return {"is_toxic": False, "confidence": 0.0}
    try:
        results = _toxic_pipe(text[:512])
        scores = results[0] if isinstance(results[0], list) else results
        toxic_score = 0.0
        for item in scores:
            if item.get("label", "").lower() == "toxic":
                toxic_score = item.get("score", 0.0)
                break
        return {
            "is_toxic": toxic_score >= HATE_THRESHOLD,
            "confidence": round(toxic_score, 3)
        }
    except Exception:
        return {"is_toxic": False, "confidence": 0.0}


# ─── Layer 3C: Groq structured fact extraction ───────────────────────────────
#
# Instead of asking the LLM to pick a label (which requires interpreting
# overlapping definitions), we ask it to answer specific yes/no questions.
# The label is decided in Python from those facts via decide_label().
# This is unit-testable and easier to debug when something goes wrong.

# How many texts to pack into one Groq request.
# 20 texts ≈ 1,500–2,000 tokens input + 600 tokens output — well within
# the 8,000 token/hour limit. Reduces 50 single calls to 2–3 batch calls.
GROQ_BATCH_SIZE = 20

BATCH_PROMPT = """You are a content moderation assistant. For each numbered text below, answer the same yes/no questions. Return ONLY a valid JSON array — one object per text, in order. No explanation outside the array.

Questions for each text:
- mentions_protected_group: race, religion, caste, gender, nationality, sexuality, or disability referenced? (true/false)
- uses_group_slur: a slur whose primary meaning targets a protected group, even aimed at one person? (true/false)
- contains_threat: intent to harm, punish, or intimidate — directly or indirectly? (true/false)
- is_sarcastic_demeaning: sarcastic or ironic in a way that demeans? (true/false)
- is_insult: insults or demeans a person, regardless of reason? (true/false)
- group: targeted protected group, or null. (string or null)
- reason: one sentence, most important signal. (string)

Examples of a single object:
  "You're such an idiot" → {"mentions_protected_group":false,"uses_group_slur":false,"contains_threat":false,"is_sarcastic_demeaning":false,"is_insult":true,"group":null,"reason":"Direct personal insult."}
  "People like you [RACIAL SLUR] should stay in your country" → {"mentions_protected_group":true,"uses_group_slur":true,"contains_threat":false,"is_sarcastic_demeaning":false,"is_insult":true,"group":"race","reason":"Racial slur targeting a protected group."}
  "You better delete this or you'll regret it" → {"mentions_protected_group":false,"uses_group_slur":false,"contains_threat":true,"is_sarcastic_demeaning":false,"is_insult":false,"group":null,"reason":"Implied threat."}

Return ONLY the JSON array [ {...}, {...}, ... ]."""


def _strip_think(raw: str) -> str:
    """Remove <think>...</think> blocks that qwen3 sometimes emits."""
    return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()


def _extract_json(raw: str) -> str:
    """Pull out the first {...} or [...] block from the response."""
    raw = _strip_think(raw)
    if "```" in raw:
        for part in raw.split("```"):
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith(("{", "[")):
                return part
    # Try array first, then object
    for open_c, close_c in [("[", "]"), ("{", "}")]:
        start = raw.find(open_c)
        end   = raw.rfind(close_c)
        if start != -1 and end != -1 and end > start:
            return raw[start:end + 1]
    return raw


def _parse_facts(raw: str) -> dict | None:
    """Parse a single-object JSON response."""
    try:
        json_str = _extract_json(raw)
        facts = json.loads(json_str)
        if isinstance(facts, list):
            facts = facts[0]
        return facts
    except Exception:
        return None


def decide_label(facts: dict) -> str:
    """
    Decide the label from structured facts. Priority order:
    1. Threat — explicit or implied harm
    2. Hate speech — group slur OR (group reference + insult)
    3. Sarcastic hate — sarcasm used to demean
    4. Abusive — personal insult, no group reference
    5. Neutral — none of the above
    """
    if facts.get("contains_threat"):
        return "threatening"
    if facts.get("uses_group_slur") or (
        facts.get("mentions_protected_group") and facts.get("is_insult")
    ):
        return "hate_speech"
    if facts.get("is_sarcastic_demeaning"):
        return "sarcastic_hate"
    if facts.get("is_insult"):
        return "abusive"
    return "neutral"


def _facts_to_result(facts: dict) -> dict:
    """Turn a facts dict into a classify()-compatible result dict."""
    label = decide_label(facts)
    strong = sum([
        bool(facts.get("uses_group_slur")),
        bool(facts.get("contains_threat")),
        bool(facts.get("is_insult")),
        bool(facts.get("is_sarcastic_demeaning")),
    ])
    confidence = round(min(0.60 + strong * 0.10, 0.99), 3)
    return {
        "label":      label,
        "confidence": confidence,
        "reason":     facts.get("reason", ""),
        "facts":      facts,
    }


# Tracks when the last 429 occurred (epoch seconds), or 0 if Groq is healthy.
# Cleared on the next successful call, not on server restart.
_groq_limited_until: float = 0.0


def groq_is_rate_limited() -> bool:
    """True if Groq is currently in a known rate-limited state."""
    import time as _t
    return _t.time() < _groq_limited_until


def _call_groq_with_retry(
    messages: list,
    max_retries: int = 2,
    retry_wait_cap: float = 60.0,
) -> str | None:
    """
    Call Groq with up to max_retries on 429.

    retry_wait_cap: maximum seconds to wait between retries.
      Set low (e.g. 5) for live scans so the popup doesn't freeze.
      Set high (e.g. 60) for eval runs where long waits are acceptable.

    On a 429 that exhausts all retries:
      - Sets _groq_limited_until to now + retry-after (from header).
      - Clears automatically on the next successful call.

    Returns raw response string, or None on failure.
    """
    global _groq_limited_until
    import time as _t

    if not _groq:
        return None

    for attempt in range(max_retries + 1):
        try:
            resp = _groq.with_raw_response.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=messages,
                temperature=0,
                max_tokens=600,
                timeout=45,
            )
            _groq_limited_until = 0.0          # clear on success
            return resp.parse().choices[0].message.content.strip()

        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str.lower():
                # Parse retry-after from response headers
                reset_wait = 86400.0           # default: assume 24-hour daily cap
                try:
                    ra_str = e.response.headers.get("retry-after")
                    if ra_str:
                        reset_wait = float(ra_str)
                except Exception:
                    pass

                wait = min(reset_wait, retry_wait_cap)
                if attempt < max_retries and wait <= retry_wait_cap:
                    _t.sleep(wait)
                    continue
                else:
                    _groq_limited_until = _t.time() + reset_wait
                    return None
            # Non-rate-limit error — don't retry
            return None
    return None


def groq_classify_batch(
    texts: list[str],
    retry_wait_cap: float = 5.0,
) -> list[dict | None]:
    """
    Classify a batch of texts in a single Groq request.

    Each text is tagged with an id so we can detect dropped or reordered
    items in the response. Missing items fall back to None individually
    rather than failing the whole batch.

    retry_wait_cap: passed to _call_groq_with_retry.
      Default 5s suits live scans. Pass 60.0 for eval runs.

    Returns a list of result dicts parallel to `texts`, or None for each
    text the LLM failed to answer.
    """
    if not texts:
        return []

    # Tag each text with a stable id so we can validate the response order
    tagged = [{"id": i, "text": t} for i, t in enumerate(texts)]
    numbered = "\n".join(f"[{item['id']}] {item['text']}" for item in tagged)

    # Updated prompt: require id field in every response object
    batch_prompt_with_ids = BATCH_PROMPT + (
        "\n\nIMPORTANT: Each response object must include an \"id\" field "
        "matching the [id] in the input. Return objects in any order — they "
        "will be matched by id, not position."
    )

    messages = [
        {"role": "system", "content": batch_prompt_with_ids},
        {"role": "user",   "content": numbered},
    ]

    raw = _call_groq_with_retry(messages, retry_wait_cap=retry_wait_cap)
    if raw is None:
        return [None] * len(texts)

    try:
        json_str = _extract_json(raw)
        parsed = json.loads(json_str)
        if not isinstance(parsed, list):
            parsed = [parsed]
    except Exception:
        return [None] * len(texts)

    # Build id → facts map
    id_to_facts: dict[int, dict] = {}
    for item in parsed:
        if not isinstance(item, dict):
            continue
        # Accept "id" as int or string
        try:
            item_id = int(item.get("id", -1))
        except (TypeError, ValueError):
            item_id = -1
        if 0 <= item_id < len(texts):
            id_to_facts[item_id] = item

    # Build results in input order; None for any missing id
    results: list[dict | None] = []
    for i in range(len(texts)):
        facts = id_to_facts.get(i)
        if facts is None:
            results.append(None)
        else:
            results.append(_facts_to_result(facts))

    missing = results.count(None)
    if missing:
        # Log but don't raise — caller handles None items via fallback
        import logging
        logging.getLogger(__name__).warning(
            "groq_classify_batch: %d/%d items missing from response",
            missing, len(texts),
        )

    return results


def groq_classify(text: str) -> dict | None:
    """
    Single-text convenience wrapper around groq_classify_batch.
    Returns a result dict or None on failure.
    """
    results = groq_classify_batch([text])
    return results[0] if results else None


# ─── Slur vocabulary for Groq-unavailable fallback ───────────────────────────
# Unambiguous group slurs — heavy reclaimed/AAVE terms excluded.
# "nigga" excluded: too common in AAVE in-group Twitter usage.
_UNAMBIGUOUS_SLURS = re.compile(
    r"\b(nigger|kike|spic|wetback|chink|gook|tranny|coon|raghead|"
    r"towelhead|beaner|slant|hymie|dago|wop|jap|injun|sand\s*nigger|"
    r"white\s*trash|faggot|dyke)\b",
    re.IGNORECASE
)
# Context-dependent: "nigga" only with explicit group-attack phrasing
_CONTEXT_SLURS = re.compile(
    r"(nigga).{0,50}"
    r"(hate|kill|inferior|back to|get out|don.t belong|"
    r"all\s+you|you\s+people|your\s+kind|should\s+(be|go|stay)|"
    r"ruining|destroying|belong\s+in)",
    re.IGNORECASE
)


# ─── Main classify ────────────────────────────────────────────────────────────

def classify(text: str) -> dict:
    """
    Ensemble pipeline — three signals, LLM always assigns final label:

    1. Keywords  — instant pattern match, any language. High confidence
                   hits skip toxic-bert (the LLM still runs for the label).
    2. toxic-bert — English toxicity classifier. If it clears the text AND
                   the LLM also returns neutral (confidence >= 0.72 cutoff),
                   the item is marked neutral without a Groq call.
    3. Groq LLM  — assigns the final fine-grained label and reason.
                   Runs on everything flagged by keywords or toxic-bert,
                   and on clean text above the LLM-catch threshold.

    Keywords and toxic-bert are binary gates; Groq provides the label.
    When Groq is unavailable, keywords and toxic-bert results are used directly.
    """

    # Layer 1: Keywords
    kw = keyword_check(text)
    if kw["found"]:
        g = groq_classify(text)
        if g and g["label"] != "neutral":
            g["binary_confidence"] = kw["confidence"]
            g["escalated_to_fine_grained"] = True
            return g
        # Groq unavailable or disagrees — trust keyword
        return {
            "label": kw["label"],
            "confidence": kw["confidence"],
            "reason": f"Pattern matched: {kw['label']}",
            "binary_confidence": kw["confidence"],
            "escalated_to_fine_grained": False
        }

    # Layer 2: toxic-bert
    tb = toxic_bert_check(text)
    if not tb["is_toxic"]:
        # Give Groq one chance to catch implicit threats/hate/sarcasm
        g = groq_classify(text)
        if g and g["label"] != "neutral" and g["confidence"] >= 0.72:
            g["binary_confidence"] = tb["confidence"]
            g["escalated_to_fine_grained"] = True
            return g
        return {
            "label": "neutral",
            "confidence": round(1.0 - tb["confidence"], 3),
            "reason": "Passed all checks",
            "binary_confidence": tb["confidence"],
            "escalated_to_fine_grained": False
        }

    # toxic-bert flagged — get fine-grained label from Groq
    g = groq_classify(text)
    if g:
        g["binary_confidence"] = tb["confidence"]
        g["escalated_to_fine_grained"] = True
        return g

    has_unambiguous  = bool(_UNAMBIGUOUS_SLURS.search(text))
    has_ctx_attack   = bool(_CONTEXT_SLURS.search(text))
    fallback_label   = "hate_speech" if (has_unambiguous or has_ctx_attack) else "abusive"

    return {
        "label": fallback_label,
        "confidence": tb["confidence"],
        "reason": "Flagged by toxicity classifier (Groq unavailable — slur-based fallback)",
        "binary_confidence": tb["confidence"],
        "escalated_to_fine_grained": False,
        "groq_used": False,
    }
