import os

from dotenv import load_dotenv

load_dotenv()

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
# Tried in order when GEMINI_MODEL is overloaded
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash-lite").split(",") if m.strip()]

# LLM: "gemini" (cloud, gets redacted text only) or "ollama" (local, offline)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")  # fits a 4 GB GPU
LLM_TRACE_FILE = os.getenv("LLM_TRACE_FILE", "data/logs/llm_trace.jsonl")
LLM_TRACE_CONTENT = os.getenv("LLM_TRACE_CONTENT", "false").lower() == "true"  # also log prompt/response text

# Speech-to-text
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")  # "cuda" or "cpu"
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8_float16")
# Whisper sometimes writes Hindi in Devanagari; convert it to Roman Hinglish so the
# masking rules and the note see one script.
ROMANIZE_HINDI = os.getenv("ROMANIZE_HINDI", "true").lower() == "true"

# Speaker diarization (pyannote). CPU by default so it doesn't compete with
# Whisper for the 4 GB GPU; set to "cuda" to try it on the GPU.
DIARIZATION_DEVICE = os.getenv("DIARIZATION_DEVICE", "cpu")
MAX_SPEAKERS = int(os.getenv("MAX_SPEAKERS", "3"))  # doctor, patient, maybe an attendant

# Storage
DB_PATH = os.getenv("DB_PATH", "data/cliniscan.db")
INDEX_DIR = os.getenv("INDEX_DIR", "data/indexes")  # per-patient FAISS indexes

# Shown on the home page and printed notes / prescriptions
CLINIC_NAME = os.getenv("CLINIC_NAME", "CliniScan AI")
CLINIC_ADDRESS = os.getenv("CLINIC_ADDRESS", "")
DOCTOR_NAME = os.getenv("DOCTOR_NAME", "Doctor")
DOCTOR_DEGREE = os.getenv("DOCTOR_DEGREE", "")
DOCTOR_REG_NO = os.getenv("DOCTOR_REG_NO", "")
# Shows the System page (latency + LLM trace). Meant for development, not for doctors.
SHOW_SYSTEM_PAGE = os.getenv("SHOW_SYSTEM_PAGE", "false").lower() == "true"

# If set, the REST API requires this value in an X-API-Key header (set it before exposing the API).
API_KEY = os.getenv("API_KEY", "")
# Public demo: shows a "don't enter real patient data" banner and adds sample patients to an empty database.
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"

# Report Q&A
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")  # small, runs on CPU

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LATENCY_LOG_FILE = os.getenv("LATENCY_LOG_FILE", "data/logs/latency.jsonl")  # empty = off
