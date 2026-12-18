"""
Davidson et al. (2017) Stratified Evaluation
=============================================
Dataset: tdavidson/hate_speech_offensive (24,783 English tweets)
  class 0 = hate_speech   (5.8%,  1,430 rows)
  class 1 = offensive      (77.4%, 19,190 rows)
  class 2 = neither        (16.8%, 4,163 rows)

Sample: 70 rows stratified per class = 210 total.
Fits within qwen/qwen3.8-27b's rate limit of 100 req/hr in ~3 hours
(the pipeline calls Groq at most once per text, sometimes zero).

Label mapping (HateLens → Davidson):
  HateLens label      | Davidson class
  --------------------|---------------
  hate_speech         | 0 (hate speech)
  threatening         | 1 (offensive)  — Davidson has no "threat" class
  abusive             | 1 (offensive)
  sarcastic_hate      | 1 (offensive)
  neutral             | 2 (neither)

Binary mapping:
  flagged  = HateLens label in {hate_speech, threatening, abusive, sarcastic_hate}
  davidson_flagged = Davidson class in {0, 1}

Reported metrics:
  1. Binary: flagged vs not-flagged  — precision, recall, F1
  2. Per Davidson class (0/1/2): precision, recall, F1
  3. Hate-speech-only: how often Davidson class-0 → HateLens hate_speech

Run:
  source venv/bin/activate
  python3 eval_davidson.py

Output is written to eval_davidson_results.txt and printed to stdout.
Takes ~2-3 hours due to rate limits (100 req/hr on qwen/qwen3.8-27b).
Add --fast to use keyword+toxic-bert only (no Groq), which is instant.
"""

import sys
import time
import random
import argparse
from collections import defaultdict, Counter
from datasets import load_dataset

# Allow running from any working directory
import os
sys.path.insert(0, os.path.dirname(__file__))

from detector import detect_language
from normalizer import normalize_to_english
from classifier import classify


# ─── Config ───────────────────────────────────────────────────────────────────

SAMPLE_PER_CLASS = 70          # 70 × 3 classes = 210 total
RANDOM_SEED = 42
GROQ_CALL_DELAY = 1.5          # seconds between calls to stay under 100/hr
                                # 210 calls × 1.5s = 315s ≈ 5 min if no waits

# Davidson class → readable name
DAVIDSON_NAMES = {0: "hate_speech", 1: "offensive", 2: "neither"}

# HateLens label → Davidson class (for per-class accuracy)
LABEL_TO_DAVIDSON = {
    "hate_speech":    0,
    "threatening":    1,
    "abusive":        1,
    "sarcastic_hate": 1,
    "neutral":        2,
}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def stratified_sample(dataset, n_per_class: int, seed: int) -> list:
    """Return n_per_class rows from each Davidson class (0, 1, 2)."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in dataset:
        buckets[row["class"]].append(row)
    sample = []
    for cls in [0, 1, 2]:
        rows = buckets[cls]
        chosen = rng.sample(rows, min(n_per_class, len(rows)))
        sample.extend(chosen)
    rng.shuffle(sample)
    return sample


def predict(text: str) -> dict:
    """Full pipeline: detect → translate if needed → classify."""
    lang = detect_language(text)
    if lang["is_english"]:
        english = text
    else:
        t = normalize_to_english(text, lang["name"])
        english = t["translated"]
    return classify(english)


def precision_recall_f1(tp, fp, fn) -> tuple:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


# ─── Main ─────────────────────────────────────────────────────────────────────

def run(fast: bool = False):
    if fast:
        # Monkey-patch groq_classify out so only keywords + toxic-bert run
        import classifier as clf_module
        clf_module.groq_classify = lambda text: None
        print("[eval] --fast mode: Groq disabled, using keywords + toxic-bert only")

    print("[eval] Loading Davidson dataset...")
    import os
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    load_kwargs = {"split": "train"}
    if hf_token:
        load_kwargs["token"] = hf_token
    ds = load_dataset("tdavidson/hate_speech_offensive", **load_kwargs)
    sample = stratified_sample(ds, SAMPLE_PER_CLASS, RANDOM_SEED)
    print(f"[eval] Sample: {len(sample)} rows "
          f"({Counter(r['class'] for r in sample)})")

    rows = []        # (davidson_class, hatelens_label, confidence)
    errors = 0

    for i, row in enumerate(sample):
        tweet = row["tweet"]
        d_class = row["class"]

        try:
            result = predict(tweet)
            hl_label = result["label"]
            conf = result["confidence"]
        except Exception as e:
            print(f"  [!] Error on row {i}: {e}")
            hl_label = "neutral"
            conf = 0.0
            errors += 1

        rows.append((d_class, hl_label, conf))

        # Progress
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(sample)} done...")

        # Rate-limit pause (skip for fast mode — no Groq calls)
        if not fast:
            time.sleep(GROQ_CALL_DELAY)

    # ── Compute metrics ───────────────────────────────────────────────────────

    lines = []
    lines.append("=" * 65)
    lines.append("HateLens × Davidson Evaluation")
    lines.append(f"Sample: {len(sample)} rows ({SAMPLE_PER_CLASS} per class), seed={RANDOM_SEED}")
    lines.append(f"Mode: {'fast (no Groq)' if fast else 'full pipeline'}")
    lines.append("=" * 65)

    # 1. Binary: flagged vs not-flagged
    lines.append("\n── 1. Binary: flagged vs not-flagged ──")
    lines.append("   flagged  = HateLens predicts hate_speech / threatening / abusive / sarcastic_hate")
    lines.append("   positive = Davidson class 0 or 1 (hate or offensive)")
    tp = fp = fn = tn = 0
    for d_class, hl_label, _ in rows:
        pred_flag  = hl_label != "neutral"
        true_flag  = d_class in {0, 1}
        if pred_flag and true_flag:   tp += 1
        elif pred_flag and not true_flag: fp += 1
        elif not pred_flag and true_flag: fn += 1
        else:                         tn += 1
    p, r, f = precision_recall_f1(tp, fp, fn)
    acc = (tp + tn) / len(rows)
    lines.append(f"   TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    lines.append(f"   Accuracy : {acc:.3f}")
    lines.append(f"   Precision: {p:.3f}")
    lines.append(f"   Recall   : {r:.3f}")
    lines.append(f"   F1       : {f:.3f}")

    # 2. Per Davidson class
    lines.append("\n── 2. Per Davidson class ──")
    lines.append("   Mapping: hate_speech→0, threatening/abusive/sarcastic_hate→1, neutral→2")
    for d_cls in [0, 1, 2]:
        tp2 = fp2 = fn2 = 0
        for d_class, hl_label, _ in rows:
            pred_cls = LABEL_TO_DAVIDSON[hl_label]
            if d_class == d_cls and pred_cls == d_cls: tp2 += 1
            elif d_class != d_cls and pred_cls == d_cls: fp2 += 1
            elif d_class == d_cls and pred_cls != d_cls: fn2 += 1
        p2, r2, f2 = precision_recall_f1(tp2, fp2, fn2)
        lines.append(f"   class {d_cls} ({DAVIDSON_NAMES[d_cls]:12}): "
                     f"TP={tp2:3} FP={fp2:3} FN={fn2:3}  P={p2:.3f}  R={r2:.3f}  F1={f2:.3f}")

    # 3. Hate-speech-only: Davidson class 0 → HateLens hate_speech
    lines.append("\n── 3. Hate-speech detection (Davidson class 0 only) ──")
    hate_rows = [(d, hl) for d, hl, _ in rows if d == 0]
    correct_hate = sum(1 for _, hl in hate_rows if hl == "hate_speech")
    flagged_hate = sum(1 for _, hl in hate_rows if hl != "neutral")
    lines.append(f"   {len(hate_rows)} Davidson hate-speech rows")
    lines.append(f"   Labeled hate_speech by HateLens : {correct_hate} ({correct_hate/len(hate_rows)*100:.1f}%)")
    lines.append(f"   Flagged (any non-neutral)        : {flagged_hate} ({flagged_hate/len(hate_rows)*100:.1f}%)")
    lines.append(f"   Missed (labeled neutral)         : {len(hate_rows)-flagged_hate} ({(len(hate_rows)-flagged_hate)/len(hate_rows)*100:.1f}%)")

    # 4. HateLens label distribution on this sample
    lines.append("\n── 4. HateLens label distribution ──")
    hl_counts = Counter(hl for _, hl, _ in rows)
    for label, count in sorted(hl_counts.items(), key=lambda x: -x[1]):
        lines.append(f"   {label:16}: {count:3}  ({count/len(rows)*100:.1f}%)")

    # 5. Errors
    if errors:
        lines.append(f"\n── Errors: {errors} pipeline failures (labeled neutral) ──")

    lines.append("\n" + "=" * 65)

    output = "\n".join(lines)
    print(output)

    # Save to file
    out_path = os.path.join(os.path.dirname(__file__), "eval_davidson_results.txt")
    with open(out_path, "w") as f_out:
        f_out.write(output + "\n")
    print(f"\n[eval] Results saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="Skip Groq calls (keywords + toxic-bert only). Instant but incomplete.")
    args = parser.parse_args()
    run(fast=args.fast)
