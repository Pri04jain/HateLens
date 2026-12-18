"""
LAYER 2: Multilingual Normalization
Idea borrowed from: Gemini's multilingual strength
Tool: Groq API (free — 14,400 requests/day, llama-3.1-8b-instant)

Translates non-English text to English so the classifier in Layer 3
can operate on a consistent input language.

Only called when Layer 1 detects a non-English language.
"""

from groq import Groq
from config import GROQ_API_KEY

_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


def normalize_to_english(text: str, source_language: str) -> dict:
    """
    Translate text to English using Groq.

    Args:
        text: Non-English text to translate
        source_language: Language name (e.g. 'Hindi', 'Hindi (Romanized)', 'Urdu')

    Returns:
        {
            "translated": "English translation here",
            "success": True,
            "error": None
        }
    """
    if not _client:
        return {"translated": text, "success": False, "error": "GROQ_API_KEY not set"}

    # Hinglish (Roman-script Hindi) needs an explicit note — otherwise the LLM
    # may treat it as a different language and produce inverted/wrong translations.
    if source_language == "Hindi (Romanized)":
        lang_note = (
            "Hindi written in Roman/Latin script (Hinglish). "
            "This is Hindi spoken phonetically in English letters, NOT Indonesian or any other language."
        )
    else:
        lang_note = source_language

    prompt = (
        f"Translate the following {lang_note} text to English. "
        f"Return ONLY the translation, nothing else. "
        f"Preserve the original meaning exactly including any offensive or emotional tone — "
        f"do not soften or change the meaning.\n\n"
        f"Text: {text}"
    )

    try:
        response = _client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=512,
            timeout=15
        )
        translated = response.choices[0].message.content.strip()
        return {"translated": translated, "success": True, "error": None}

    except Exception as e:
        return {"translated": text, "success": False, "error": str(e)}
