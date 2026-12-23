from pathlib import Path
from os import getenv
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
TOPICS_DIR = BASE_DIR / "data" / "topics"
MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_PAGES = 100
OLLAMA_URL = getenv("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = getenv("CHAT_MODEL", "llama3.2:3b")
MIN_SIM = float(getenv("MIN_SIM", "0.64"))
MIN_IMAGE_SIM = float(getenv("MIN_IMAGE_SIM", "0.74"))
TOP_K = int(getenv("TOP_K", "4"))
SEMANTIC_WEIGHT = float(getenv("SEMANTIC_WEIGHT", "0.6"))
KEYWORD_WEIGHT = 1 - SEMANTIC_WEIGHT
IMAGE_WEIGHT = float(getenv("IMAGE_WEIGHT", "0.6"))
KEYWORD_BONUS = float(getenv("KEYWORD_BONUS", "0.03"))
KEYWORD_GATE = float(getenv("KEYWORD_GATE", "0.70"))
