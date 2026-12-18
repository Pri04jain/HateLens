"""
Flask Backend — Main Entry Point
Hate Speech Detection API for Chrome Extension

Endpoints:
  POST /analyze       — Analyze a list of text chunks
  GET  /health        — Health check
"""

from flask import Flask, request, jsonify
from flask_cors import CORS

from detector import detect_language
from normalizer import normalize_to_english
from classifier import classify, groq_classify_batch, groq_is_rate_limited, GROQ_BATCH_SIZE
from config import MAX_COMMENTS_PER_SCAN

app = Flask(__name__)

# Allow requests from Chrome extension (any origin)
CORS(app)


# ─── Health Check ─────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":           "running",
        "max_per_scan":     MAX_COMMENTS_PER_SCAN,
        "groq_available":   not groq_is_rate_limited(),
        "groq_batch_size":  GROQ_BATCH_SIZE,
    })


# ─── Main Analysis Endpoint ───────────────────────────────────────────────────

@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Analyze a list of text chunks extracted from a webpage.

    Request body:  { "texts": ["comment 1", "comment 2", ...] }

    Response:
    {
        "results": [ { "original", "translated", "language",
                        "label", "confidence", "reason",
                        "groq_used" }, ... ],
        "summary": { "total", "hate_speech", "abusive", "threatening",
                     "sarcastic_hate", "neutral" },
        "degraded_mode": false   -- true when Groq is rate-limited
    }

    Batching: texts that need Groq classification are grouped into batches
    of GROQ_BATCH_SIZE and sent in one request each. A 50-item scan uses
    2–3 Groq requests instead of up to 50.
    """
    data = request.get_json(silent=True)
    if not data or "texts" not in data:
        return jsonify({"error": "Request must include a 'texts' array"}), 400
    if not isinstance(data["texts"], list):
        return jsonify({"error": "'texts' must be an array"}), 400

    texts = [t for t in data["texts"][:MAX_COMMENTS_PER_SCAN]]

    # ── Step 1: language detection + translation for every text ──────────────
    prepared = []  # list of (original, english_text, language)
    for raw_text in texts:
        if not raw_text or not isinstance(raw_text, str) or len(raw_text.strip()) < 3:
            prepared.append((raw_text or "", "", None))  # None = skip
            continue
        t = raw_text.strip()
        lang = detect_language(t)
        if lang["is_english"]:
            english = t
        else:
            english = normalize_to_english(t, lang["name"])["translated"]
        prepared.append((t, english, lang))

    # ── Step 2: keyword + toxic-bert pass to find which texts need Groq ──────
    # For each text, run layers 1–2. Items that layers 1–2 can't resolve
    # are queued for Groq batch. Items already decided skip Groq entirely.
    from classifier import keyword_check, toxic_bert_check, decide_label
    import classifier as clf

    partial = []  # (original, english, lang, pre_result | None)
    groq_needed = []  # (index_in_partial, english_text)

    for original, english, lang in prepared:
        if lang is None:
            partial.append((original, english, lang, {
                "label": "neutral", "confidence": 1.0,
                "reason": "Too short to analyze", "groq_used": False
            }))
            continue

        kw = keyword_check(english)
        if kw["found"]:
            # Keywords decided — still queue for Groq to get fine-grained label
            groq_needed.append((len(partial), english))
            partial.append((original, english, lang, {"_kw": kw}))
        else:
            tb = toxic_bert_check(english)
            if tb["is_toxic"]:
                # toxic-bert flagged — queue for Groq
                groq_needed.append((len(partial), english))
                partial.append((original, english, lang, {"_tb": tb}))
            else:
                # Clean — Groq gets one chance via the normal classify() path
                # but we don't batch these; they hit the low-usage path
                result = classify(english)
                result.setdefault("groq_used", result.get("escalated_to_fine_grained", False))
                partial.append((original, english, lang, result))

    # ── Step 3: batch Groq calls for flagged texts ───────────────────────────
    if groq_needed:
        # Split into batches; use a short retry_wait_cap so the popup never hangs
        for batch_start in range(0, len(groq_needed), GROQ_BATCH_SIZE):
            batch = groq_needed[batch_start:batch_start + GROQ_BATCH_SIZE]
            indices = [idx for idx, _ in batch]
            etexts  = [et  for _, et in batch]
            batch_results = groq_classify_batch(etexts, retry_wait_cap=5.0)

            for (idx, _), groq_result in zip(batch, batch_results):
                original, english, lang, pre = partial[idx]
                kw  = pre.get("_kw")
                tb  = pre.get("_tb")

                if groq_result and groq_result["label"] != "neutral":
                    groq_result["groq_used"] = True
                    groq_result["source"] = "llm"
                    groq_result["binary_confidence"] = (
                        kw["confidence"] if kw else
                        (tb["confidence"] if tb else 0.0)
                    )
                    partial[idx] = (original, english, lang, groq_result)
                else:
                    # Groq unavailable or returned neutral — use fallback
                    full = classify(english)
                    full.setdefault("groq_used", False)
                    full.setdefault("source", "fallback")
                    partial[idx] = (original, english, lang, full)

    # ── Step 4: build response ────────────────────────────────────────────────
    import classifier as clf_mod
    degraded = groq_is_rate_limited()

    results = []
    summary = {
        "total": len(partial),
        "hate_speech": 0, "abusive": 0,
        "threatening": 0, "sarcastic_hate": 0, "neutral": 0,
    }

    for original, english, lang, classification in partial:
        label = classification.get("label", "neutral")
        result = {
            "original":              original,
            "translated":            english if lang and not lang["is_english"] else None,
            "language":              lang or {"code": "en", "name": "English", "is_english": True},
            "label":                 label,
            "confidence":            classification.get("confidence", 1.0),
            "reason":                classification.get("reason", ""),
            "source":                classification.get("source", "keyword"),
        }
        results.append(result)
        if label in summary:
            summary[label] += 1

    return jsonify({
        "results":      results,
        "summary":      summary,
        "degraded_mode": degraded,
    })


# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Hate Speech Detection Backend")
    print("  Running on http://localhost:5001")
    print("  Extension can reach it at http://localhost:5001/analyze")
    print("=" * 60)
    app.run(debug=False, port=5001)
