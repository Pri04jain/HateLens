import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
# Put your keys in a .env file in this folder, never hardcode them here.
# See .env.example for the format.

HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- HuggingFace Model ---
HF_MODEL_URL = "https://api-inference.huggingface.co/models/cardiffnlp/twitter-roberta-base-hate-latest"

# --- Groq Model ---
# Rate limit on free tier: 100 requests/hour, 8,000 tokens/hour
# (This is specific to qwen/qwen3.8-27b — Llama models have higher limits)
GROQ_MODEL = "qwen/qwen3.8-27b"

# --- Processing limits ---
# Max comments to process per page scan to stay within free tier rate limits
# At ~1.5s per item with the Groq call, 50 items takes ~75 seconds
MAX_COMMENTS_PER_SCAN = 50

# --- Confidence threshold ---
# toxic-bert hate confidence must exceed this to trigger the Groq fine-grained label
HATE_THRESHOLD = 0.65
