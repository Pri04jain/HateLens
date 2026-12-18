# HateLens — Hate Speech Detection for Hinglish and English

![Tests](https://github.com/Pri04jain/HateLens/actions/workflows/tests.yml/badge.svg)

I spend a lot of time reading comments on YouTube and Reddit, and I kept noticing that existing moderation tools miss a huge chunk of what's actually being said — anything written in Hinglish. Hinglish is Roman-script Hindi mixed with English, and it's how a massive amount of online conversation in India actually happens. Tools like Google's Perspective API work well for English but fall apart the moment someone switches between Hindi and English mid-sentence, which is constant in Indian social media.

I wanted something that could scan a page I'm reading, highlight the toxic content, and actually understand what's being said in Hinglish — not just flag English words. That's what HateLens does.

---

## Demo

![HateLens in action](hate-speech-extension/submission/demo.png)

<!-- To record the demo GIF:
  1. Start the backend: cd backend && source venv/bin/activate && python app.py
  2. Load the extension in Chrome (see Setup below)
  3. Open any page with comments — YouTube works well, scroll to comments first
  4. Click the HateLens icon and hit Scan This Page
  5. If Groq is unavailable, the amber degraded-mode banner appears
  6. Record with Kap (macOS) or similar, export as GIF, save as submission/demo.gif
  7. Replace the img src above with submission/demo.gif
-->

---

## The core problem: langdetect doesn't know Hinglish exists

Before I could classify anything, I needed to detect what language it was in. I tried `langdetect` — the standard Python library — and found it completely breaks on Hinglish. It called my Hinglish test sentences Somali 24% of the time, Indonesian 20%, Swahili 19%, Tagalog 13%. Not one of 100 Hinglish samples was correctly identified as Hindi. When the language detection fails, the whole translation step fails with it, and the classifier ends up working on garbage.

The fix I built: a vocabulary pre-pass that checks for unambiguous Hindi tokens before calling `langdetect`. If two or more strong Hindi words appear in the text, it's labeled Hindi directly without going through `langdetect`. Simple idea, but it moved Hinglish detection from 0% to 87%.

| | langdetect alone | with pre-pass |
|---|---|---|
| Hinglish correctly identified | 0 / 100 (0%) | 87 / 100 (87%) |
| English false-positive rate | 0 / 95 (0%) | 3 / 95 (3.2%) |
| Devanagari correctly identified | — | 94 / 95 (98.9%) |

The 13 misses are all very short sentences (≤ 6 tokens) where only one strong Hindi word appears. The threshold needs two hits to avoid false positives on English words that overlap with Hindi (`hi`, `are`, `na`), so short sentences can slip through. That's a known trade-off I haven't fully solved.

---

## How it works

```
Webpage Text
     ↓
Layer 1: Language Detection
         Hinglish vocabulary pre-pass → langdetect fallback
     ↓
Layer 2: Translation to English (Groq/Qwen — if non-English)
     ↓
Layer 3A: Keyword Rules (Hinglish + English patterns — instant)
     ↓
Layer 3B: toxic-bert (local English toxicity model)
     ↓
Layer 3C: Groq/Qwen LLM — structured fact extraction, label decided in Python
     ↓
Highlight on page + summary in popup
```

Keyword rules and toxic-bert act as cheap binary gates. If either fires, the text goes to the LLM. The LLM doesn't pick a label directly — instead it answers yes/no questions (`uses_group_slur`, `contains_threat`, `is_insult`, etc.) and a Python function called `decide_label()` turns those facts into a category. This makes the classification logic testable: I can write unit tests for `decide_label()` without any API calls.

The LLM sends up to 20 texts in one request (batched), so a 50-item page scan uses 2–3 Groq requests instead of 50. If Groq hits its daily limit, the pipeline falls back to the keyword rules and a slur vocabulary, and the popup shows an amber warning so you know results are from the fallback.

---

## Categories

| Label | What it covers |
|---|---|
| `hate_speech` | Identity-based attacks — race, religion, gender, caste, nationality |
| `threatening` | Direct or implied threats and intimidation |
| `abusive` | Personal insults not tied to identity |
| `sarcastic_hate` | Sarcasm used to demean |
| `neutral` | Disagreement or criticism that doesn't fit the above |

---

## Evaluation

### Davidson et al. (2017) — English tweets

I evaluated on the Davidson hate speech dataset (24,783 labeled tweets, 3 classes) using stratified sampling. All numbers below use **seed-42, the development split** — the slur vocabulary was built by looking at these rows, so these numbers tell you how well the system fits the data it was designed on, not how it generalises. The held-out final numbers (seed-999, never examined) are pending a Groq quota refill.

| Config | hate→`hate_speech` | offensive→`hate_speech` (wrong) | neutral flagged | Binary F1 | Fallbacks |
|---|---|---|---|---|---|
| Old pipeline (hardcoded `abusive` on fallback) | 0 / 70 (0%) | 0 / 70 (0%) | 8 / 70 (11%) | 0.90 | 120 / 210 |
| Slur fallback, AAVE-fixed | 20 / 70 (29%) | 0 / 70 (0%) | 8 / 70 (11%) | 0.90 | 120 / 210 |
| New fact prompt, Groq — 0 fallbacks | — pending | — | — | — | 0 |
| Full pipeline, Groq + slur fallback | — pending | — | — | — | 0 |

A few things worth explaining here:

Binary F1 is identical across the first two rows because both `hate_speech` and `abusive` count as flagged in a binary metric. Changing a label from one to the other doesn't affect F1 — it only affects whether the sub-label is right.

The slur vocabulary originally included `nigga`, which caused false positives on AAVE in-group usage — exactly the racial bias problem Davidson's own paper documents. I removed it as a standalone trigger and it now only fires when it co-occurs with explicit group-attack phrasing. That brought offensive false positives from 5/70 to 0/70, at the cost of a small drop in hate recall.

The 50 missed hate rows are hate without a recognizable slur — contextual contempt, euphemisms, implied identity attacks. Those need the LLM to catch, which is what the pending rows measure.

**Annotator agreement on the 70 hate rows:**

| | Caught (20) | Missed (50) |
|---|---|---|
| Mean annotator agreement | 0.81 | 0.74 |
| Unanimous (all annotators agreed it was hate) | 12 / 20 (60%) | 10 / 50 (20%) |

The system catches rows where annotators agreed more. The 10 unanimous-hate rows still missed all contain hate without a word from the vocabulary — that's a gap in coverage, not a labeling ambiguity.

---

## Languages

English and Hinglish are tested and evaluated. Other languages go through Qwen translation before classification — Qwen handles most languages reasonably well — but I haven't measured accuracy on non-English, non-Hinglish content. Arabic, French, German and Spanish are on the list.

---

## Running it

### What you need

| Service | Where to get it | Free tier |
|---|---|---|
| Groq API key | [console.groq.com](https://console.groq.com) | 100 req/day (resets every 24h) |
| HuggingFace token | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) | Free read-only |

### Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# add your GROQ_API_KEY and HF_API_TOKEN to .env

python app.py
# → Running on http://localhost:5001
```

### Extension

1. Go to `chrome://extensions`
2. Turn on **Developer Mode**
3. Click **Load Unpacked** → select the `extension/` folder
4. Click the HateLens icon in your toolbar

### Using it

Navigate to any page with comments — YouTube, Reddit, Twitter, news sites. Click **Scan This Page**. Flagged text gets highlighted in-place; a summary shows in the popup.

> For local `file://` pages: `chrome://extensions` → HateLens → Details → enable "Allow access to file URLs"

---

## Color coding

| Color | Category |
|---|---|
| 🔴 Red | Hate Speech |
| 🟠 Orange | Abusive |
| 🟡 Yellow | Threatening |
| 🟣 Purple | Sarcastic Hate |

Neutral content is not highlighted.

---

## Privacy

The extension only reads a page when you click **Scan This Page** — it uses the `activeTab` permission, so it has no access to anything you're not actively scanning. Text goes to your locally-running Flask backend, which calls the Groq API. Your API key stays in `.env` on your machine and never touches the extension code.

---

## Rate limits and deployment

The free Groq tier gives 100 requests/day. A 50-item page scan uses 2–3 batched requests, so a shared key supports roughly 33–50 scans per day. A few options depending on how you want to use it:

- **Personal use:** one key per person, no sharing, never hits limits in practice
- **Higher limits:** Groq's Llama models have 14,400 req/day on the same free tier — swap `qwen/qwen3.8-27b` for `llama-3.1-8b-instant` in `config.py` and test that the batch JSON format still works
- **No key:** the pipeline degrades gracefully to keyword rules + slur vocabulary and shows a banner in the popup — accurate enough for demos

---

## Known issues

- Max 50 text chunks per scan to stay within rate limits
- Requires the Flask backend running locally (no hosted version yet)
- `hate_speech` sub-label recall on the development split: 29%. The held-out number is pending
- Short Hinglish sentences (≤ 6 tokens) can miss the pre-pass threshold
- Infinite scroll pages need a manual re-scan as new content loads

---

## What's next

1. Run the held-out eval (seed-999) for a real generalisation number
2. Test on Arabic, French, German, Spanish
3. Ablation: measure how much each layer (keywords / toxic-bert / LLM) contributes individually
4. Remove the local backend requirement — move to a hosted API
5. Auto-scan new content with a MutationObserver

---

**GitHub:** https://github.com/Pri04jain/HateLens
