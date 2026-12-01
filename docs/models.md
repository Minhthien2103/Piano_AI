# Pipeline Models & Engines Registry

This document inventories every AI model, signal-processing algorithm, and symbolic engine used across **Piano AI**, along with its configuration hook in [`../src/config.py`](../src/config.py) and candidate upgrade paths.

## Active Pipeline Inventory

| Stage | Current Model / Engine | Type | Code Owner | Config / Env Override | Current Limitations & Next Upgrade Candidates |
|---|---|---|---|---|---|
| **1A. OMR — Default (AI GPU)** | **HOMR** (`segnet_fp16` + `TrOMR`) | UNet + Vision Transformer (CUDA ONNX) | `src/omr/homr_runner.py` | `PIANO_AI_HOMR_ENV_DIR`, `PIANO_AI_HOMR_EXE` | Isolated in `homr_env` (`python=3.11`, `homr[cuda]`, `onnxruntime-gpu`). Runs CUDA `--gpu force --no-title` (~10–15s/page on RTX 4060); ~0.97–1.00 F1 on clean sheets; clean RGB input. |
| **1B. OMR — Fast (CPU)** | **Audiveris** + Image Preprocessor | Rule-based Java CLI + Soft Luma Cleanup | `src/omr/audiveris_runner.py`, `src/omr/preprocessor.py` | `PIANO_AI_AUDIVERIS_BIN` | Fast CPU fallback (`~3–8s`); `preprocessor.py` lifts pastel highlights/watermarks smoothly and upscales `<4MP` scans cleanly for Audiveris. |
| **1C. OMR Post-Processor** | **XML Repair & LH Clef Guard** | Deterministic MusicXML Post-Processor | `src/omr/postprocessor.py`, `src/omr/mxml_merge.py` | UI toggle (`fix_lh_octave`, default on) | Repairs mid-system missed F-clefs via diatonic `G2 -> F4` remapping + `<clef>` injection (protecting valid Bass measures & opening G-clef pieces), syncs multi-page keys, and filters tempo pitch outliers. |
| **2. Score Parser & Difficulty** | **`music21`** (`9.1.0`) | Symbolic Music Toolkit | `src/parser/mxml_parser.py`, `src/analyzer/` | — | Flattens polyphonic `<voice>` streams, combines RH+LH per measure with durations, and reuses one parsed score. |
| **3A. RAG Embeddings** | **`intfloat/multilingual-e5-small`** + **Qdrant** (`:memory:`) | Multilingual SentenceTransformers + Vector DB | `src/rag/embeddings.py` | `PIANO_AI_EMBEDDING_MODEL`, `PIANO_AI_EMBEDDING_DEVICE` / `--embed-device` | Runs on CPU by default (~1s on upload, <50ms/query) to reserve GPU VRAM for Ollama 7B/14B + HOMR. |
| **3B. RAG Tutor LLM** | **`qwen2.5:7b`** (via **Ollama**) | Local Instruction LLM (Streaming) | `src/rag/chatbot.py` | `PIANO_AI_OLLAMA_MODEL` / `--slm 7b\|14b` | Streams tokens live via `/api/chat`. Installed local models: `qwen2.5:7b` (`--slm 7b`), `qwen2.5:14b` (`--slm 14b`), `llama3:latest`. |
| **4A. Pitch Tracking** | **Spotify `basic-pitch`** (`ICASSP_2022_MODEL_PATH`) + Cleanup | Lightweight CNN Polyphonic AMT | `src/audio/pitch_tracker.py` | `PIANO_AI_ONSET_THRESHOLD`, `PIANO_AI_FRAME_THRESHOLD`, `PIANO_AI_MIN_NOTE_MS` | Re-merges buffer-split sustained notes (`<=35ms` gap) and suppresses weak short harmonic overtones (`+12/+19/+24`); runs well on CPU. |
| **4B. Score Following** | **Polyphonic Onset-Cluster `librosa.sequence.dtw`** | Iterative Dynamic Time Warping | `src/audio/score_follower.py` | — | Aligns 1–4 measure excerpts with 55ms onset clustering, RH/LH/Both hand filter, `<60ms` fast-run order tolerance, rejection threshold, and sequence-ordered grading (`benchmark_audio.py`). |
| **5. Browser Synth** | **`smplr` (`SplendidGrandPiano`, `bright_acoustic_piano`, `ElectricPiano CP80`) + `Tone.js` (`14.8.49`)** | WebAudio Sampler | `src/ui/js/piano_roll.js` | — | Selectable header dropdown with *Cause I Love You* GT demo (`/api/demo/piano-sample`) and `Tone.Sampler` Salamander fallback; bundle locally in `src/ui/assets/` if 100% offline playback is needed. |

## Guidelines When Swapping Models

1. Keep model identifiers and thresholds in [`../src/config.py`](../src/config.py) rather than hardcoding inside route handlers or runners.
2. Benchmark replacements quantitatively before removing the previous default:
   - **OMR:** use `src/omr/compare_omr.py` against benchmark folders under `data/piano_sheet/benchmark/`.
   - **Pitch Tracking & Alignment:** evaluate note-level Precision / Recall / F1 on `data/audio/test/` (synthetic) and `data/audio/demo/` (real acoustic piano).
3. Record accepted model replacements as a short decision note in `docs/decisions/` and update the table above.
