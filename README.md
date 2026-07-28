# 🎹 Piano AI Tutor

Piano AI Tutor is an intelligent, full-stack application designed to help acoustic piano players analyze sheet music, learn music theory, and practice efficiently. It combines Optical Music Recognition (OMR), Retrieval-Augmented Generation (RAG) powered by LLMs, audio pitch tracking, and interactive visualizations to create a comprehensive digital practice assistant.

## ✨ Features

### 1. Dual-Engine Optical Music Recognition (OMR)
Upload any sheet music as an Image or PDF, and the app will automatically convert it into structured MusicXML.
- **Fast Mode (Audiveris):** A robust rule-based engine utilizing adaptive binarization and contrast enhancement. Great for standard, clean sheet music.
- **Pro Mode (Oemer):** A deep-learning based engine (U-Net architecture) run in an isolated environment. Highly accurate for complex layouts, dense chords, and intricate notation.

### 2. Sheet Music Analysis & Practice Planning
Automatically breaks down the difficulty of your uploaded sheet music across multiple metrics:
- Key Complexity, Rhythmic Complexity, Chord Density, Hand Span, Note Density, and Pitch Range.
- Generates a targeted **Practice Plan** and identifies the top 5 **Hardest Measures** so you know exactly where to focus your effort.

### 3. Interactive Piano Roll
A beautiful, Synthesia-style falling notes piano roll visualization:
- Accurate 88-key piano keyboard layout.
- Real-time MIDI playback directly in your browser using Tone.js and WebAudio.

### 4. AI Music Theory Tutor (RAG)
Have questions about fingerings, chord progressions, or musical terms?
- The app parses your MusicXML into semantic chunks and embeds them using a HuggingFace model.
- Chat with a local LLM (e.g., Llama 3 via Langchain) that acts as your expert tutor, grounding its answers strictly in the context of your uploaded sheet music.

### 5. Pitch Tracking & Practice Verification (Beta)
Record yourself playing a measure and upload the audio to get instant feedback.
- Uses advanced acoustic pitch tracking (Constant-Q Transform and harmonic filtering) to detect the exact notes you played.
- Automatically compares your playing against the expected notes from the sheet music measure, highlighting missing or extra notes.

## 🛠️ Architecture & Tech Stack

- **Frontend & App Framework:** Streamlit (`main.py`) with custom HTML/JS/Canvas components.
- **OMR Engines:**
  - Audiveris (Java CLI)
  - Oemer (Python U-Net, ONNX Runtime GPU)
- **Score Parsing:** `music21`
- **RAG Pipeline:** LangChain, Qdrant (Local Vector DB), HuggingFace Embeddings (`all-MiniLM-L6-v2`), Ollama (Local Llama 3)
- **Audio Processing:** Librosa, NumPy, SciPy (CQT + Peak Detection)
- **Audio Playback:** Tone.js

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Conda (Miniconda/Anaconda)
- [Audiveris](https://github.com/Audiveris/audiveris) installed and added to your system PATH
- [Ollama](https://ollama.com/) running locally with the `llama3` model installed (`ollama run llama3`)

### Installation

1. **Clone the repository and set up the main environment:**
   ```bash
   git clone https://github.com/yourusername/Piano_AI.git
   cd Piano_AI
   conda create -n project python=3.13
   conda activate project
   pip install -r requirements.txt
   ```
   *(Note: Ensure all dependencies from Phase 1-3 such as `music21`, `langchain`, `qdrant-client`, `librosa`, etc., are installed in the `project` environment).*

2. **Set up the isolated Oemer environment (for Pro OMR mode):**
   Run the provided setup script to create the dedicated `oemer_env` with proper ONNX Runtime GPU bindings.
   ```cmd
   setup_oemer.bat
   ```

### Running the Application

Start the Streamlit web server:
```bash
conda activate project
streamlit run src/app/main.py
```

## 🗺️ Roadmap

- **Phase 3 Upgrade:** Transition from CQT-based offline pitch tracking to high-accuracy neural detection using Spotify's `basic-pitch`, followed by live microphone streaming and Dynamic Time Warping (DTW) score alignment.
- **Phase 5 (Future):** Fine-tuning the Oemer models on a custom annotated dataset of complex piano sheets (e.g., Vietnamese pop arrangements) to push accuracy bounds further.