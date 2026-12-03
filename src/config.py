"""
Centralized configuration for models, external binaries, and pipeline thresholds.
Override via environment variables when testing alternative models or paths.
"""

import os
import sys

# --- Directories ---
DATA_DIR = os.getenv("PIANO_AI_DATA_DIR", "data")
RAW_MUSICXML_DIR = os.getenv(
    "PIANO_AI_RAW_MUSICXML_DIR",
    os.path.join(DATA_DIR, "piano_sheet", "raw_musicxml"),
)
BENCHMARK_DIR = os.getenv(
    "PIANO_AI_BENCHMARK_DIR",
    os.path.join(DATA_DIR, "piano_sheet", "benchmark"),
)

# --- Stage 1: Optical Music Recognition (OMR) ---
AUDIVERIS_DEFAULT_WIN = r"C:\Program Files\Audiveris\Audiveris.exe"
OMR_AUDIVERIS_BIN = os.getenv(
    "PIANO_AI_AUDIVERIS_BIN",
    AUDIVERIS_DEFAULT_WIN if os.path.exists(AUDIVERIS_DEFAULT_WIN) else "Audiveris",
)

def _resolve_default_homr_env_dir() -> str:
    """Locate the isolated `homr_env` directory relative to the active Conda/Python prefix."""
    conda_prefix = os.getenv("CONDA_PREFIX") or os.path.dirname(sys.executable)
    envs_root = os.path.dirname(conda_prefix)
    if os.path.basename(envs_root).lower() == "envs":
        candidate = os.path.join(envs_root, "homr_env")
        if os.path.isdir(candidate):
            return candidate
    for root_base in (
        os.path.expanduser("~"),
        os.getenv("LOCALAPPDATA", ""),
        os.getenv("ProgramData", ""),
    ):
        if not root_base:
            continue
        for distro in ("anaconda3", "miniconda3", "miniforge3", "mambaforge"):
            candidate = os.path.join(root_base, distro, "envs", "homr_env")
            if os.path.isdir(candidate):
                return candidate
    return os.path.join(os.path.expanduser("~"), "anaconda3", "envs", "homr_env")


OMR_HOMR_ENV_DIR = os.getenv(
    "PIANO_AI_HOMR_ENV_DIR",
    _resolve_default_homr_env_dir(),
)
_HOMR_BIN_REL = (
    os.path.join("Scripts", "homr.exe")
    if os.name == "nt"
    else os.path.join("bin", "homr")
)
OMR_HOMR_EXE = os.getenv(
    "PIANO_AI_HOMR_EXE",
    os.path.join(OMR_HOMR_ENV_DIR, _HOMR_BIN_REL),
)

# --- Stage 2: RAG Embeddings & LLM Tutor ---
EMBEDDING_MODEL_NAME = os.getenv("PIANO_AI_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
EMBEDDING_DEVICE = os.getenv("PIANO_AI_EMBEDDING_DEVICE", "cpu")
VECTOR_COLLECTION_NAME = "music_score"
RAG_TOP_K = int(os.getenv("PIANO_AI_RAG_TOP_K", "5"))

SLM_PRESETS = {
    "7b": "qwen2.5:7b",
    "14b": "qwen2.5:14b",
    "llama3": "llama3:latest",
}
OLLAMA_MODEL_NAME = os.getenv("PIANO_AI_OLLAMA_MODEL", SLM_PRESETS["7b"])
OLLAMA_TEMPERATURE = float(os.getenv("PIANO_AI_OLLAMA_TEMP", "0.2"))


def resolve_slm_model(choice: str | None) -> str:
    """Map shorthand aliases ('7b', '14b', 'llama3') or explicit Ollama tags to model names."""
    raw = (choice or "").strip()
    if not raw:
        return OLLAMA_MODEL_NAME
    return SLM_PRESETS.get(raw.lower(), raw)

# --- Stage 3: Acoustic Pitch Tracking & Alignment ---
PITCH_ONSET_THRESHOLD = float(os.getenv("PIANO_AI_ONSET_THRESHOLD", "0.6"))
PITCH_FRAME_THRESHOLD = float(os.getenv("PIANO_AI_FRAME_THRESHOLD", "0.5"))
PITCH_MIN_NOTE_LEN_MS = int(os.getenv("PIANO_AI_MIN_NOTE_MS", "100"))


def get_pipeline_models_metadata() -> list[dict]:
    """Return structured metadata of all active models/engines in the pipeline."""
    active_embed_model = os.getenv("PIANO_AI_EMBEDDING_MODEL", EMBEDDING_MODEL_NAME)
    active_embed_device = os.getenv("PIANO_AI_EMBEDDING_DEVICE", EMBEDDING_DEVICE)
    active_slm = os.getenv("PIANO_AI_OLLAMA_MODEL", OLLAMA_MODEL_NAME)
    return [
        {
            "stage": "OMR (Default · AI GPU)",
            "name": "HOMR (SegNet FP16 + TrOMR Transformer)",
            "kind": "ONNX Transformer OMR (CUDA GPU)",
            "runtime": "Conda 'homr_env' (--gpu force --no-title)",
            "module": "src/omr/homr_runner.py",
            "notes": "~10–15s/page on RTX GPU; strong mid-system clef/key/rhythm accuracy; clean RGB input.",
        },
        {
            "stage": "OMR (Fast · CPU)",
            "name": "Audiveris CLI + Preprocessor",
            "kind": "Rule-based OMR (CPU)",
            "runtime": OMR_AUDIVERIS_BIN,
            "module": "src/omr/audiveris_runner.py, src/omr/preprocessor.py",
            "notes": "Pastel highlight/watermark cleanup, gentle contrast, 8–18MP upscale.",
        },
        {
            "stage": "Score Parser & Analyzer",
            "name": "music21",
            "kind": "Symbolic Music Analysis",
            "runtime": "Main Python env (project)",
            "module": "src/parser/mxml_parser.py, src/analyzer/",
            "notes": "Extracts Piano Roll JSON, 6-metric difficulty, and measure chunks.",
        },
        {
            "stage": "RAG Embeddings",
            "name": active_embed_model,
            "kind": "Multilingual SentenceTransformers + Qdrant (:memory:)",
            "runtime": f"device={active_embed_device}",
            "module": "src/rag/embeddings.py",
            "notes": f"VI/EN multilingual retrieval; top-{RAG_TOP_K} chunks + exact measure match.",
        },
        {
            "stage": "RAG Tutor LLM",
            "name": active_slm,
            "kind": "Local LLM via Ollama (Streaming)",
            "runtime": f"ChatOllama (temp={OLLAMA_TEMPERATURE})",
            "module": "src/rag/chatbot.py",
            "notes": "Streams tokens live; switch via --slm 7b|14b or PIANO_AI_OLLAMA_MODEL.",
        },
        {
            "stage": "Pitch Tracking",
            "name": "Spotify basic-pitch (ICASSP 2022)",
            "kind": "Polyphonic Neural AMT + Cleanup",
            "runtime": f"onset={PITCH_ONSET_THRESHOLD}, frame={PITCH_FRAME_THRESHOLD}, min={PITCH_MIN_NOTE_LEN_MS}ms",
            "module": "src/audio/pitch_tracker.py",
            "notes": "Merges split sustained notes (<=45ms gap) & filters weak harmonic overtones.",
        },
        {
            "stage": "Score Alignment",
            "name": "Polyphonic Cluster DTW (librosa.sequence.dtw)",
            "kind": "Iterative Sequence Alignment",
            "runtime": "NumPy / Librosa",
            "module": "src/audio/score_follower.py",
            "notes": "Aligns 1–4 measure excerpts with 55ms chord grouping, hand filter, & fast-run tolerance.",
        },
        {
            "stage": "Piano Synth (Browser)",
            "name": "smplr (Splendid Grand / CP80 / Bright Acoustic) + Tone.js",
            "kind": "WebAudio Sampler",
            "runtime": "Browser Client",
            "module": "src/ui/js/piano_roll.js",
            "notes": "Selectable 88-key sound presets with GT Cause I Love You demo.",
        },
    ]
