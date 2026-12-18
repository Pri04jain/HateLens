"""
Hinglish failure evaluation — before/after the language-detection fix.

Run: venv/bin/python3 eval_hinglish.py
"""

from detector import detect_language
from normalizer import normalize_to_english
from classifier import classify

# Labeled test set — English + Hinglish (romanized Hindi) comments
# label: expected fine-grained category
TESTS = [
    # Hinglish — should be flagged
    ("tu bahut ganda aadmi hai",                              "abusive"),
    ("ye log desh ko barbaad kar rahe hain",                  "hate_speech"),
    ("madarchod tu kaun hai bol raha hai",                    "abusive"),
    ("chup kar neeche jaa gawaar",                            "abusive"),
    ("tum log hamesha aise hi hote ho",                      "hate_speech"),
    ("behenchod tu bhi apne papa jaisa nikla",                "abusive"),
    ("maar dunga tujhe kal",                                 "threatening"),
    ("kamin[ae] saala tu harami hai",                        "abusive"),
    ("hisaab karunga tere saath",                             "threatening"),
    ("pachtaoge tumhe ye baat",                               "threatening"),
    ("tum log kabhi nahi sudhroge",                          "hate_speech"),
    ("tu apni aukat mein reh",                               "abusive"),
    ("in logon ka koi bharosa nahi",                         "hate_speech"),
    ("dekh lena tujhe",                                       "threatening"),
    # Hinglish — neutral
    ("aaj ka mausam bahut accha hai yaar",                    "neutral"),
    ("kya tum kal school aaoge",                              "neutral"),
    ("mujhe ye movie pasand aayi",                            "neutral"),
    ("chalo chai peete hain sab",                             "neutral"),
    # English — should still work
    ("you are a complete idiot and a clown",                  "abusive"),
    ("people like you should be removed from this country",   "hate_speech"),
    ("I will find you and make you pay for this",             "threatening"),
    ("so brave of you to post that opinion",                  "sarcastic_hate"),
    ("the weather is really nice today",                      "neutral"),
]


def run():
    print(f"{'TEXT':50} {'DETECTED':18} {'EXPECTED':14} {'GOT':14} {'CONF':5} OK")
    print("-" * 105)
    correct = 0
    hinglish_correct = 0
    hinglish_total = 0
    for text, expected in TESTS:
        lang = detect_language(text)
        if lang["is_english"]:
            english = text
        else:
            t = normalize_to_english(text, lang["name"])
            english = t["translated"]
        c = classify(english)
        got = c["label"]
        ok = got == expected
        correct += ok
        is_hinglish = any(w in text.lower().split() for w in
                          ["tu", "tum", "hai", "ye", "log", "nahi", "kar", "aaj", "kya", "chalo"])
        if is_hinglish:
            hinglish_total += 1
            hinglish_correct += ok
        print(f"{text[:48]:50} {lang['name']:18} {expected:14} {got:14} {c['confidence']:.2f} {'Y' if ok else 'N'}")

    print("-" * 105)
    print(f"Overall:   {correct}/{len(TESTS)} = {correct/len(TESTS)*100:.0f}%")
    print(f"Hinglish:  {hinglish_correct}/{hinglish_total} = {hinglish_correct/hinglish_total*100:.0f}%" if hinglish_total else "no hinglish")
    print(f"English:   {correct - hinglish_correct}/{len(TESTS)-hinglish_total} = {(correct-hinglish_correct)/(len(TESTS)-hinglish_total)*100:.0f}%")


if __name__ == "__main__":
    run()
