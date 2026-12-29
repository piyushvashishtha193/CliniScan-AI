import os
import time

from dotenv import load_dotenv

load_dotenv()

# pyannote reports the length of every recording to its makers unless this is off (it must be set before pyannote is imported)
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"
# Presidio's email check would download a list of internet domains; the list that comes with the package is enough
os.environ.setdefault("TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS", "")

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
# Tried in order when GEMINI_MODEL is overloaded or stuck
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-flash-lite-latest").split(",") if m.strip()]
GEMINI_TIMEOUT = float(os.getenv("GEMINI_TIMEOUT", "12"))  # seconds; then the next model is tried

# LLM: "gemini" (cloud, gets redacted text only) or "ollama" (local, offline)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")  # fits a 4 GB GPU
LLM_TRACE_FILE = os.getenv("LLM_TRACE_FILE", "data/logs/llm_trace.jsonl")
LLM_TRACE_CONTENT = os.getenv("LLM_TRACE_CONTENT", "false").lower() == "true"  # also log prompt/response text

# Speech-to-text
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")  # "cuda" or "cpu"
# small heard "defen" for Brufen in a real Hinglish visit, medium heard Brufen. Without a graphics card medium is too slow.
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "medium" if WHISPER_DEVICE == "cuda" else "small")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8_float16")
# Whisper sometimes writes Hindi in Devanagari; convert it to Roman Hinglish so the
# masking rules and the note see one script.
ROMANIZE_HINDI = os.getenv("ROMANIZE_HINDI", "true").lower() == "true"

# Speaker diarization (pyannote). CPU by default so it doesn't compete with
# Whisper for the 4 GB GPU; set to "cuda" to try it on the GPU.
DIARIZATION_DEVICE = os.getenv("DIARIZATION_DEVICE", "cpu")
# pyannote looks at 10 s windows, moving on by this share of a window. 0.1 is pyannote's own default;
# 0.2 needs half the work, which is most of the waiting time on a CPU.
DIARIZATION_STEP = float(os.getenv("DIARIZATION_STEP", "0.2"))
# A visit has at least two people. Without this, two similar voices can come out as one speaker.
MIN_SPEAKERS = int(os.getenv("MIN_SPEAKERS", "2"))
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
# Light version for a small free server (Streamlit Community Cloud): no recording or audio upload. The demo
# recording was turned into text earlier; masking, roles, the note and report Q&A run live.
LIGHT_MODE = os.getenv("LIGHT_MODE", "false").lower() == "true"
if LIGHT_MODE:
    # For one 34 MB model the plain download was faster than Hugging Face's Xet and took half the memory
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
if os.getenv("TZ") and hasattr(time, "tzset"):  # e.g. TZ=Asia/Kolkata on a server in another country
    time.tzset()

# Report Q&A
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")  # small, runs on CPU
# A small server runs out of memory on a long scan
MAX_REPORT_MB = 5 if LIGHT_MODE else 100
MAX_REPORT_PAGES = 5 if LIGHT_MODE else None

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LATENCY_LOG_FILE = os.getenv("LATENCY_LOG_FILE", "data/logs/latency.jsonl")  # empty = off
