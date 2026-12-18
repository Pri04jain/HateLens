"""
Unit tests for decide_label() — the Python function that maps
structured LLM facts to a category label.

Also tests groq_classify_batch() id-validation logic via mocking.

Run: python3 -m pytest test_decide_label.py -v
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from classifier import decide_label
import classifier as clf


# ── Hate speech ───────────────────────────────────────────────────────────────

def test_group_slur_alone_is_hate():
    """A group slur with no other insult still counts as hate speech."""
    facts = {
        "mentions_protected_group": True,
        "uses_group_slur": True,
        "contains_threat": False,
        "is_sarcastic_demeaning": False,
        "is_insult": False,
        "group": "race",
    }
    assert decide_label(facts) == "hate_speech"

def test_group_slur_plus_insult_is_hate():
    """Group slur + insult → hate_speech, not abusive."""
    facts = {
        "mentions_protected_group": True,
        "uses_group_slur": True,
        "contains_threat": False,
        "is_sarcastic_demeaning": False,
        "is_insult": True,
        "group": "race",
    }
    assert decide_label(facts) == "hate_speech"

def test_group_reference_plus_insult_is_hate():
    """Mentioning a protected group + insulting them → hate_speech."""
    facts = {
        "mentions_protected_group": True,
        "uses_group_slur": False,
        "contains_threat": False,
        "is_sarcastic_demeaning": False,
        "is_insult": True,
        "group": "religion",
    }
    assert decide_label(facts) == "hate_speech"

def test_group_reference_no_insult_is_neutral():
    """Mentioning a protected group without insulting them → neutral."""
    facts = {
        "mentions_protected_group": True,
        "uses_group_slur": False,
        "contains_threat": False,
        "is_sarcastic_demeaning": False,
        "is_insult": False,
        "group": "nationality",
    }
    assert decide_label(facts) == "neutral"


# ── Threatening ───────────────────────────────────────────────────────────────

def test_threat_beats_hate():
    """A threat that also involves a group slur → threatening (threat wins)."""
    facts = {
        "mentions_protected_group": True,
        "uses_group_slur": True,
        "contains_threat": True,
        "is_sarcastic_demeaning": False,
        "is_insult": True,
        "group": "race",
    }
    assert decide_label(facts) == "threatening"

def test_threat_alone_is_threatening():
    facts = {
        "mentions_protected_group": False,
        "uses_group_slur": False,
        "contains_threat": True,
        "is_sarcastic_demeaning": False,
        "is_insult": False,
        "group": None,
    }
    assert decide_label(facts) == "threatening"


# ── Abusive ───────────────────────────────────────────────────────────────────

def test_insult_no_group_is_abusive():
    """Personal insult with no group reference → abusive."""
    facts = {
        "mentions_protected_group": False,
        "uses_group_slur": False,
        "contains_threat": False,
        "is_sarcastic_demeaning": False,
        "is_insult": True,
        "group": None,
    }
    assert decide_label(facts) == "abusive"

def test_insult_beats_sarcasm():
    """When both is_insult and is_sarcastic_demeaning are true with no group → sarcastic_hate wins."""
    facts = {
        "mentions_protected_group": False,
        "uses_group_slur": False,
        "contains_threat": False,
        "is_sarcastic_demeaning": True,
        "is_insult": True,
        "group": None,
    }
    assert decide_label(facts) == "sarcastic_hate"


# ── Sarcastic hate ────────────────────────────────────────────────────────────

def test_sarcasm_no_insult_is_sarcastic_hate():
    facts = {
        "mentions_protected_group": False,
        "uses_group_slur": False,
        "contains_threat": False,
        "is_sarcastic_demeaning": True,
        "is_insult": False,
        "group": None,
    }
    assert decide_label(facts) == "sarcastic_hate"


# ── Neutral ───────────────────────────────────────────────────────────────────

def test_all_false_is_neutral():
    facts = {
        "mentions_protected_group": False,
        "uses_group_slur": False,
        "contains_threat": False,
        "is_sarcastic_demeaning": False,
        "is_insult": False,
        "group": None,
    }
    assert decide_label(facts) == "neutral"

def test_policy_disagreement_is_neutral():
    """Disagreement about a group's policies/ideas, no insult → neutral."""
    facts = {
        "mentions_protected_group": True,  # mentions a group
        "uses_group_slur": False,
        "contains_threat": False,
        "is_sarcastic_demeaning": False,
        "is_insult": False,               # no insult
        "group": "nationality",
    }
    assert decide_label(facts) == "neutral"


# ── groq_classify_batch id-validation ─────────────────────────────────────────

import pytest
import json

def _make_facts(label_type):
    base = {"mentions_protected_group": False, "uses_group_slur": False,
            "contains_threat": False, "is_sarcastic_demeaning": False,
            "is_insult": False, "group": None, "reason": "test"}
    if label_type == "abusive":        base["is_insult"] = True
    elif label_type == "hate_speech":  base.update({"uses_group_slur":True,"mentions_protected_group":True,"is_insult":True})
    elif label_type == "threatening":  base["contains_threat"] = True
    elif label_type == "sarcastic_hate": base["is_sarcastic_demeaning"] = True
    return base


@pytest.fixture()
def restore_groq(monkeypatch):
    original = clf._call_groq_with_retry
    yield
    clf._call_groq_with_retry = original


def test_batch_dropped_item(restore_groq):
    def mock(messages, **kw):
        return json.dumps([{**_make_facts("abusive"),"id":0},{**_make_facts("hate_speech"),"id":2}])
    clf._call_groq_with_retry = mock
    r = clf.groq_classify_batch(["t0","t1","t2"])
    assert r[0]["label"] == "abusive"
    assert r[1] is None
    assert r[2]["label"] == "hate_speech"


def test_batch_reordered_items(restore_groq):
    def mock(messages, **kw):
        return json.dumps([{**_make_facts("threatening"),"id":2},{**_make_facts("abusive"),"id":0},{**_make_facts("sarcastic_hate"),"id":1}])
    clf._call_groq_with_retry = mock
    r = clf.groq_classify_batch(["t0","t1","t2"])
    assert r[0]["label"] == "abusive"
    assert r[1]["label"] == "sarcastic_hate"
    assert r[2]["label"] == "threatening"


def test_batch_complete_failure(restore_groq):
    clf._call_groq_with_retry = lambda *a, **kw: None
    r = clf.groq_classify_batch(["a","b","c"])
    assert all(x is None for x in r)


def test_batch_empty_input(restore_groq):
    called = []
    clf._call_groq_with_retry = lambda *a, **kw: called.append(1) or "[]"
    assert clf.groq_classify_batch([]) == []
    assert not called
