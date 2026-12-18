"""
Davidson Before/After Evaluation — Structured Fact Extraction
=============================================================
Compares the original prompt (ask for label directly) vs the new approach
(extract yes/no facts, decide label in Python).

Split design:
  - Excludes the 70 hate rows already used in eval_davidson.py (seed=42)
  - Dev set  (seed=100): 50 hate + 50 offensive + 50 neutral = 150 rows
    Use this to verify the approach works before looking at test numbers.
  - Test set (seed=200): 70 hate + 70 offensive + 70 neutral = 210 rows
    Run once at the end. Do not iterate on results from this set.

Reported metrics (before vs after, on test set):
  Hate rows (class 0)     → hate_speech label   (the gap we're fixing)
  Offensive rows (class 1)→ incorrectly labeled hate_speech  (cost check)
  Neutral rows (class 2)  → flagged as anything  (false positive rate)

Rate limit: qwen/qwen3.8-27b has 100 req/day on the free tier.
  Dev set  = 150 Groq calls → needs 2 days if starting from 0
  Test set = 210 Groq calls → needs 3 days
  Use --fast to run with keywords + toxic-bert only (no Groq, instant).

Run:
  source venv/bin/activate
  python3 eval_davidson_v2.py --split dev [--fast]
  python3 eval_davidson_v2.py --split test [--fast]
"""

import os, sys, time, random, argparse
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(__file__))

from datasets import load_dataset
from detector import detect_language
from normalizer import normalize_to_english
from classifier import classify, groq_is_rate_limited


# ─── Splits ───────────────────────────────────────────────────────────────────

ORIGINAL_70_SEED = 42     # rows already used — excluded from both splits
DEV_SEED         = 100
TEST_SEED        = 200
FINAL_SEED       = 999   # never touched until the very last run
DEV_N            = 50     # per class
TEST_N           = 70     # per class


def build_splits(dataset):
    """Return (dev_rows, test_rows), each a list of Davidson rows."""
    # Collect rows by class, excluding original 70 hate rows
    rng_orig = random.Random(ORIGINAL_70_SEED)
    buckets_full = defaultdict(list)
    for row in dataset:
        buckets_full[row["class"]].append(row)

    used_tweets = set(r["tweet"] for r in rng_orig.sample(buckets_full[0], 70))

    buckets = defaultdict(list)
    for row in dataset:
        if row["class"] == 0 and row["tweet"] in used_tweets:
            continue
        buckets[row["class"]].append(row)

    def sample_classes(seed, n):
        rng = random.Random(seed)
        rows = []
        for cls in [0, 1, 2]:
            rows.extend(rng.sample(buckets[cls], n))
        rng.shuffle(rows)
        return rows

    return sample_classes(DEV_SEED, DEV_N), sample_classes(TEST_SEED, TEST_N), sample_classes(FINAL_SEED, TEST_N)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def predict(text: str) -> dict:
    lang = detect_language(text)
    english = text if lang["is_english"] else normalize_to_english(text, lang["name"])["translated"]
    # Use long retry_wait_cap for eval — hanging is acceptable, silent failure is not
    import classifier as _clf
    orig_batch = _clf.groq_classify_batch
    def patched_batch(texts, retry_wait_cap=5.0):
        return orig_batch(texts, retry_wait_cap=60.0)
    _clf.groq_classify_batch = patched_batch
    result = classify(english)
    _clf.groq_classify_batch = orig_batch
    return result


def p_r_f1(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2*p*r / (p+r) if (p+r) > 0 else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


# ─── Main ─────────────────────────────────────────────────────────────────────

def run(split_name: str, fast: bool, strict: bool = False):
    if fast:
        import classifier as clf_mod
        clf_mod.groq_classify = lambda text: None
        clf_mod.groq_classify_batch = lambda texts: [None] * len(texts)
        print("[eval] --fast: Groq disabled")

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HF_API_TOKEN")
    print(f"[eval] Loading dataset...")
    ds = load_dataset("tdavidson/hate_speech_offensive", split="train",
                      **({"token": hf_token} if hf_token else {}))

    dev_rows, test_rows, final_rows = build_splits(ds)
    if split_name == "dev":
        rows, n_per_class = dev_rows, DEV_N
    elif split_name == "test":
        rows, n_per_class = test_rows, TEST_N
    else:
        rows, n_per_class = final_rows, TEST_N

    print(f"[eval] {split_name.upper()} split: {len(rows)} rows "
          f"({n_per_class} per class), "
          f"{'fast (no Groq)' if fast else 'full pipeline'}")

    results = []  # (d_class, hl_label, tweet)
    fallback_rows = 0

    if fast:
        # Fast mode: keyword + toxic-bert only, no Groq
        for i, row in enumerate(rows):
            r = predict(row["tweet"])
            results.append((row["class"], r["label"], row["tweet"]))
            if (i+1) % 10 == 0:
                print(f"  {i+1}/{len(rows)}  fallback_so_far=0", flush=True)
    else:
        # Full pipeline: batch ALL rows through Groq in GROQ_BATCH_SIZE chunks
        # This uses ceil(len(rows) / GROQ_BATCH_SIZE) requests instead of len(rows)
        from detector import detect_language
        from normalizer import normalize_to_english
        from classifier import (keyword_check, toxic_bert_check,
                                 groq_classify_batch, GROQ_BATCH_SIZE,
                                 _UNAMBIGUOUS_SLURS, _CONTEXT_SLURS)

        # Step 1: translate non-English rows (all Davidson rows are English)
        english_texts = []
        for row in rows:
            lang = detect_language(row["tweet"])
            if lang["is_english"]:
                english_texts.append(row["tweet"])
            else:
                english_texts.append(
                    normalize_to_english(row["tweet"], lang["name"])["translated"]
                )

        # Step 2: keyword + toxic-bert pre-pass to find which need Groq
        pre = []   # (needs_groq: bool, kw_result, tb_result)
        groq_indices = []   # indices into rows that need a Groq call
        groq_texts   = []   # the corresponding english texts

        for i, (row, eng) in enumerate(zip(rows, english_texts)):
            kw = keyword_check(eng)
            tb = toxic_bert_check(eng)
            needs_groq = kw["found"] or tb["is_toxic"]
            pre.append((needs_groq, kw, tb))
            if needs_groq:
                groq_indices.append(i)
                groq_texts.append(eng)

        # Step 3: batch Groq calls
        groq_results_map = {}   # index → result dict | None
        for batch_start in range(0, len(groq_texts), GROQ_BATCH_SIZE):
            batch_idx = groq_indices[batch_start:batch_start + GROQ_BATCH_SIZE]
            batch_txt = groq_texts[batch_start:batch_start + GROQ_BATCH_SIZE]
            batch_res = groq_classify_batch(batch_txt, retry_wait_cap=60.0)
            for idx, res in zip(batch_idx, batch_res):
                groq_results_map[idx] = res
            done = min(batch_start + GROQ_BATCH_SIZE, len(groq_texts))
            print(f"  Groq batch {batch_start//GROQ_BATCH_SIZE + 1}: "
                  f"{done}/{len(groq_texts)} flagged texts processed", flush=True)
            time.sleep(2.0)   # stay well under 100 req/day

        # Step 4: assemble final labels
        for i, (row, eng) in enumerate(zip(rows, english_texts)):
            needs_groq, kw, tb = pre[i]
            groq_res = groq_results_map.get(i)

            if not needs_groq:
                label  = "neutral"
                source = "clean"
            elif groq_res and groq_res["label"] != "neutral":
                label  = groq_res["label"]
                source = "llm"
            else:
                # Groq unavailable or returned neutral — slur fallback
                has_unambig = bool(_UNAMBIGUOUS_SLURS.search(eng))
                has_ctx     = bool(_CONTEXT_SLURS.search(eng))
                label  = "hate_speech" if (has_unambig or has_ctx) else (
                             kw["label"] if kw["found"] else "abusive")
                source = "fallback"
                fallback_rows += 1
                if strict:
                    raise RuntimeError(
                        f"[strict] Row {i+1} hit fallback: {row['tweet'][:60]}"
                    )

            results.append((row["class"], label, row["tweet"]))
            if (i+1) % 10 == 0:
                print(f"  {i+1}/{len(rows)}  fallback_so_far={fallback_rows}", flush=True)

    # ── Report ────────────────────────────────────────────────────────────────
    lines = []
    lines.append("=" * 65)
    lines.append(f"HateLens Davidson v2 — {split_name.upper()} split")
    lines.append(f"Mode: {'fast (no Groq)' if fast else 'full pipeline (new fact-extraction prompt)'}")
    lines.append(f"{len(rows)} rows, {n_per_class} per class")
    if not fast:
        lines.append(f"Fallback rows (Groq unavailable): {fallback_rows}/{len(rows)}")
    lines.append("=" * 65)

    # 1. Hate rows → hate_speech label
    hate_rows = [(d, hl, t) for d, hl, t in results if d == 0]
    hate_correct = sum(1 for _, hl, _ in hate_rows if hl == "hate_speech")
    hate_flagged = sum(1 for _, hl, _ in hate_rows if hl != "neutral")
    lines.append(f"\n── 1. Davidson class 0 (hate speech, {len(hate_rows)} rows) ──")
    lines.append(f"   Labeled hate_speech : {hate_correct}/{len(hate_rows)} = {hate_correct/len(hate_rows)*100:.1f}%")
    lines.append(f"   Flagged (any label)  : {hate_flagged}/{len(hate_rows)} = {hate_flagged/len(hate_rows)*100:.1f}%")
    lines.append(f"   Missed (neutral)     : {len(hate_rows)-hate_flagged}/{len(hate_rows)}")
    # label distribution for hate rows
    hate_label_dist = Counter(hl for _, hl, _ in hate_rows)
    for label, count in sorted(hate_label_dist.items(), key=lambda x: -x[1]):
        lines.append(f"     {label:16}: {count:3} ({count/len(hate_rows)*100:.1f}%)")

    # 2. Offensive rows → wrongly labeled hate_speech (cost of fix)
    off_rows = [(d, hl, t) for d, hl, t in results if d == 1]
    off_wrong_hate = sum(1 for _, hl, _ in off_rows if hl == "hate_speech")
    lines.append(f"\n── 2. Davidson class 1 (offensive, {len(off_rows)} rows) — cost check ──")
    lines.append(f"   Wrongly labeled hate_speech: {off_wrong_hate}/{len(off_rows)} = {off_wrong_hate/len(off_rows)*100:.1f}%")
    off_label_dist = Counter(hl for _, hl, _ in off_rows)
    for label, count in sorted(off_label_dist.items(), key=lambda x: -x[1]):
        lines.append(f"     {label:16}: {count:3} ({count/len(off_rows)*100:.1f}%)")

    # 3. Neutral rows → false positives
    neu_rows = [(d, hl, t) for d, hl, t in results if d == 2]
    neu_flagged = sum(1 for _, hl, _ in neu_rows if hl != "neutral")
    lines.append(f"\n── 3. Davidson class 2 (neither, {len(neu_rows)} rows) — false positives ──")
    lines.append(f"   Flagged: {neu_flagged}/{len(neu_rows)} = {neu_flagged/len(neu_rows)*100:.1f}%")

    # 4. Binary F1
    lines.append(f"\n── 4. Binary F1 (flagged vs not-flagged) ──")
    tp = sum(1 for d, hl, _ in results if d in {0,1} and hl != "neutral")
    fp = sum(1 for d, hl, _ in results if d == 2 and hl != "neutral")
    fn = sum(1 for d, hl, _ in results if d in {0,1} and hl == "neutral")
    tn = sum(1 for d, hl, _ in results if d == 2 and hl == "neutral")
    p, r, f = p_r_f1(tp, fp, fn)
    lines.append(f"   TP={tp} FP={fp} FN={fn} TN={tn}")
    lines.append(f"   Precision={p:.2f}  Recall={r:.2f}  F1={f:.2f}  Acc={(tp+tn)/len(results):.2f}")

    lines.append("\n" + "=" * 65)
    output = "\n".join(lines)
    print(output)

    fname = f"eval_davidson_v2_{split_name}{'_fast' if fast else ''}_results.txt"
    out_path = os.path.join(os.path.dirname(__file__), fname)
    with open(out_path, "w") as fh:
        fh.write(output + "\n")
    print(f"\n[eval] Saved to {fname}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "final"], default="dev")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="Abort if any row hits the Groq fallback (ensures clean eval)")
    args = parser.parse_args()
    run(args.split, args.fast, args.strict)
