import streamlit as st
import tempfile
import os
import sys

# Forcefully remove legacy keras flag if it's lingering in the environment
os.environ.pop("TF_USE_LEGACY_KERAS", None)

import streamlit.components.v1 as components

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.parser.mxml_parser import MusicXMLParser
from src.rag.embeddings import DocumentEmbedder
from src.rag.chatbot import MusicTutorChatbot
from src.omr.audiveris_runner import AudiverisRunner
from src.analyzer.difficulty_scorer import DifficultyScorer
from src.analyzer.practice_advisor import PracticeAdvisor
from src.ui.piano_roll_renderer import render_piano_roll

def display_score_analysis(file_path: str):
    """Compute difficulty scores, practice plan, and hardest measures. Store in session state."""
    scorer = DifficultyScorer()
    advisor = PracticeAdvisor()
    
    metrics = scorer.analyze(file_path)
    hardest = advisor.get_hardest_measures(file_path)
    plan = advisor.generate_practice_plan(file_path, metrics)
    
    st.session_state.score_metrics = metrics
    st.session_state.score_hardest = hardest
    st.session_state.score_plan = plan
    st.session_state.score_file_path = file_path  # Kept for Phase 3 cross-phase comparison

def render_score_analysis():
    """Render the score analysis UI from session state (no file access needed)."""
    if "score_metrics" not in st.session_state:
        return
    
    metrics = st.session_state.score_metrics
    overall = metrics["overall"]
    
    # Color badge based on difficulty
    if overall <= 3:
        badge_color = "🟢"
        level = "Easy"
    elif overall <= 6:
        badge_color = "🟡"
        level = "Intermediate"
    else:
        badge_color = "🔴"
        level = "Advanced"
    
    # Score Summary Card
    st.markdown("### 📊 Score Analysis")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Difficulty", f"{overall}/10", level)
    col2.metric("Key", metrics["key"])
    col3.metric("Time", metrics["time_signature"])
    col4.metric("Measures", metrics["total_measures"])
    
    # Difficulty Breakdown
    with st.expander(f"{badge_color} Difficulty Breakdown", expanded=False):
        breakdown_labels = {
            "key_complexity": "🎵 Key Complexity",
            "rhythmic_complexity": "🥁 Rhythmic Complexity",
            "chord_density": "🎹 Chord Density",
            "hand_span": "🖐️ Hand Span",
            "note_density": "📝 Note Density",
            "range": "📏 Pitch Range",
        }
        for key, label in breakdown_labels.items():
            val = metrics.get(key, 0)
            st.progress(val / 10, text=f"{label}: {val}/10")
    
    # Practice Plan
    with st.expander("📅 Practice Plan", expanded=False):
        st.markdown(st.session_state.get("score_plan", "No plan available."))
    
    # Hardest Measures
    with st.expander("🔥 Hardest Measures", expanded=False):
        for m in st.session_state.get("score_hardest", []):
            reasons = ", ".join(m["reasons"])
            st.markdown(f"- **Measure {m['measure']}** ({m['part']}): score {m['difficulty']} — {reasons}")
    
    st.markdown("---")

st.set_page_config(page_title="Piano AI Tutor", page_icon="src/ui/assets/app_icon.png", layout="wide")

st.title("🎹 Piano RAG Web")
st.markdown("""
Welcome to the Piano AI Tutor! 
This application helps acoustic piano players analyze sheet music and learn music theory.
""")

st.sidebar.title("Navigation")
phase = st.sidebar.radio("Select Phase", [
    "Final Pipeline",
    "Phase 3: Real-Time Pitch (Beta)",
])

if phase == "Final Pipeline":
    st.header("🎹 Piano AI Tutor: Final Pipeline")
    st.info("Upload a photo/PDF of sheet music or a MusicXML file to generate the piano roll, analyze difficulty, and chat with it.")

    uploaded_files = st.file_uploader("Upload Sheet Music (Image, PDF, or MusicXML)", type=["pdf", "png", "jpg", "jpeg", "xml", "musicxml", "mxl"], accept_multiple_files=True)
    
    omr_engine = st.radio("OMR Engine", ["Fast (Audiveris)", "Pro (Oemer)"], horizontal=True)

    if uploaded_files:
        submit = st.button("Submit ➡️", type="primary")
        
        file_names_key = "|".join([f.name for f in uploaded_files])
        is_already_processed = st.session_state.get("final_processed_file") == file_names_key
        
        if submit or is_already_processed:
            if not is_already_processed:
                with st.spinner("Processing file(s)..."):
                    base_name = os.path.splitext(uploaded_files[0].name)[0]
                    
                    try:
                        import tempfile
                        from PIL import Image
                        import io
                        
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            # Case 1: MusicXML
                            if len(uploaded_files) == 1 and uploaded_files[0].name.lower().endswith(('.xml', '.musicxml', '.mxl')):
                                final_out_dir = os.path.join(os.getcwd(), "data", "piano_sheet", "raw_musicxml")
                                os.makedirs(final_out_dir, exist_ok=True)
                                musicxml_path = os.path.join(final_out_dir, uploaded_files[0].name)
                                
                                with open(musicxml_path, "wb") as f:
                                    f.write(uploaded_files[0].getvalue())
                                    
                            # Case 2: PDF
                            elif len(uploaded_files) == 1 and uploaded_files[0].name.lower().endswith('.pdf'):
                                input_path = os.path.join(tmp_dir, uploaded_files[0].name)
                                with open(input_path, "wb") as f:
                                    f.write(uploaded_files[0].getvalue())
                                    
                                if "Pro" in omr_engine:
                                    # Oemer cannot read PDFs — convert pages to images first
                                    from pdf2image import convert_from_path
                                    from src.omr.oemer_runner import OemerRunner
                                    pages = convert_from_path(input_path, dpi=200)
                                    saved_paths = []
                                    for idx, page in enumerate(pages):
                                        p = os.path.join(tmp_dir, f"{base_name}_page{idx}.png")
                                        page.save(p, format="PNG")
                                        saved_paths.append(p)
                                    omr = OemerRunner()
                                    musicxml_path = omr.process_images(saved_paths, base_name)
                                else:
                                    omr = AudiverisRunner()
                                    musicxml_path = omr.process_image(input_path)
                                
                            # Case 3: Images (Single or Multiple)
                            else:
                                from PIL import ImageEnhance
                                raw_images = [f for f in uploaded_files if not f.name.lower().endswith('.pdf')]
                                if not raw_images:
                                    raise ValueError("No valid image files found in the upload.")

                                if "Pro" in omr_engine:
                                    # Oemer is a neural network — feed clean images, no contrast hacking
                                    from src.omr.oemer_runner import OemerRunner
                                    saved_paths = []
                                    for i, f in enumerate(raw_images):
                                        img = Image.open(io.BytesIO(f.getvalue())).convert('RGB')
                                        p = os.path.join(tmp_dir, f"{base_name}_{i}.png")
                                        img.save(p, format="PNG")
                                        saved_paths.append(p)
                                    omr = OemerRunner()
                                    musicxml_path = omr.process_images(saved_paths, base_name)
                                else:
                                    # Audiveris: binarize + boost contrast/sharpness and cap resolution
                                    images = []
                                    for f in raw_images:
                                        img = Image.open(io.BytesIO(f.getvalue())).convert('RGB')
                                        
                                        # Step 1: Boost contrast and sharpness slightly to help Audiveris
                                        img = ImageEnhance.Contrast(img).enhance(1.2)
                                        img = ImageEnhance.Sharpness(img).enhance(1.2)
                                        
                                        # Step 2: Cap resolution (Audiveris crashes > 18MP or fails < 4MP)
                                        pixels = img.width * img.height
                                        if pixels > 18000000:
                                            scale = (18000000 / pixels) ** 0.5
                                            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
                                        elif pixels < 4000000:
                                            scale = (8000000 / pixels) ** 0.5
                                            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
                                        images.append(img)

                                    if len(images) == 1:
                                        input_path = os.path.join(tmp_dir, f"{base_name}.png")
                                        images[0].save(input_path, format="PNG", dpi=(300, 300))
                                    else:
                                        # Merge pages into a single PDF for Audiveris
                                        input_path = os.path.join(tmp_dir, f"{base_name}.pdf")
                                        images[0].save(input_path, save_all=True, append_images=images[1:], resolution=300.0)
                                    
                                    omr = AudiverisRunner()
                                    musicxml_path = omr.process_image(input_path)

                        st.session_state.final_musicxml_path = musicxml_path
                        st.session_state.final_musicxml_name = os.path.basename(musicxml_path)
                        
                        # 1. Parse & Embed for RAG (Phase 1/2)
                        parser = MusicXMLParser()
                        chunks = parser.parse_to_chunks(musicxml_path)
                        embedder = DocumentEmbedder()
                        vector_store = embedder.embed_chunks(chunks)
                        chatbot = MusicTutorChatbot(model_name="qwen2.5:7b")
                        st.session_state.qa_chain = chatbot.get_qa_chain(vector_store)
                        st.session_state.chatbot = chatbot

                        # 2. Analyze Difficulty
                        display_score_analysis(musicxml_path)

                        # 3. Parse for Piano Roll (Phase 4)
                        roll_data = parser.parse_to_roll(musicxml_path, fix_omr_lh_octave=False)
                        st.session_state.final_roll_data = roll_data
                        
                        st.session_state.final_processed_file = file_names_key
                        st.session_state.messages = []
                        
                    except Exception as e:
                        st.error(f"Error processing file: {e}")
                        
        # Download button for the MusicXML file
        if st.session_state.get("final_musicxml_path") and os.path.exists(st.session_state.final_musicxml_path):
            with open(st.session_state.final_musicxml_path, "rb") as f:
                st.download_button(
                    label="📥 Download MusicXML",
                    data=f,
                    file_name=st.session_state.final_musicxml_name,
                    mime="application/xml"
                )
        
        # Always render the score analysis (Difficulty, Practice Plan, etc.)
        render_score_analysis()

        # Render Piano Roll
        roll_data = st.session_state.get("final_roll_data")
        if roll_data and roll_data.get("notes"):
            st.markdown("### 🎹 Interactive Piano Roll")    
            
            note_count = len(roll_data["notes"])
            col1, col2, col3 = st.columns(3)
            col1.metric("Notes", note_count)
            col2.metric("Tempo", f"{roll_data['tempo_bpm']} BPM")
            col3.metric("Total Beats", f"{roll_data['total_beats']:.1f}")
            
            html = render_piano_roll(roll_data, height=650, key_height=100)
            components.html(html, height=650, scrolling=False)
            
            # Practice mode snippet
            st.markdown("---")
            st.markdown("### 🎤 Practice Mode (Auto Score Following)")
            st.caption("Record yourself playing a measure. The AI will automatically detect which measure you played and grade you!")
            
            col_up2, col_rec2 = st.columns(2)
            with col_up2:
                practice_audio = st.file_uploader("Upload Audio/Video", type=["wav", "mp3", "m4a", "mp4", "ogg", "flac"], key="final_practice_audio")
            with col_rec2:
                from streamlit_mic_recorder import mic_recorder
                st.markdown("<div style='margin-top: 32px;'></div>", unsafe_allow_html=True)
                recorded_practice = mic_recorder(start_prompt="🔴 Record", stop_prompt="⏹️ Stop", key='recorder_final')

            audio_bytes = None
            
            if practice_audio is not None:
                audio_bytes = practice_audio.read()
            elif recorded_practice is not None:
                audio_bytes = recorded_practice['bytes']

            if audio_bytes is not None:
                with st.spinner("Detecting your notes and aligning with the score..."):
                    from src.audio.pitch_tracker import PitchTracker
                    from src.audio.score_follower import ScoreFollower
                    from pydub import AudioSegment

                    # Determine file extension if uploaded
                    ext = ".wav"
                    if practice_audio is not None:
                        ext = os.path.splitext(practice_audio.name)[1].lower()

                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_in:
                        tmp_in.write(audio_bytes)
                        tmp_in_path = tmp_in.name
                        
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
                        tmp_out_path = tmp_out.name

                    try:
                        # Automatically convert any media format (mp4, m4a, mp3, etc) to WAV
                        audio_seg = AudioSegment.from_file(tmp_in_path)
                        audio_seg.export(tmp_out_path, format="wav")
                        
                        tracker = PitchTracker()
                        detected = tracker.detect_from_file(tmp_out_path)
                        
                        follower = ScoreFollower()
                        target_measure = follower.find_target_measure(detected, roll_data)
                        
                    except Exception as e:
                        st.error(f"Detection failed: {e}")
                        detected = []
                        target_measure = 1
                    finally:
                        if os.path.exists(tmp_in_path):
                            os.remove(tmp_in_path)
                        if os.path.exists(tmp_out_path):
                            os.remove(tmp_out_path)
                        
                st.info(f"🎯 **Auto-detected Measure {target_measure}**")

                # Expected notes for target measure
                expected_notes = set()
                for n in roll_data["notes"]:
                    if n["measure"] == target_measure:
                        expected_notes.add(n["note"])

                detected_note_names = set(d["note"] for d in detected)

                correct = expected_notes & detected_note_names
                missing = expected_notes - detected_note_names
                extra   = detected_note_names - expected_notes

                st.markdown(f"**Measure {target_measure} — Expected:** `{', '.join(sorted(expected_notes)) or 'none'}`")
                st.markdown(f"**You played:** `{', '.join(sorted(detected_note_names)) or 'nothing detected'}`")

                c1, c2, c3 = st.columns(3)
                c1.metric("✅ Correct", len(correct))
                c2.metric("❌ Missing", len(missing))
                c3.metric("⚠️ Extra", len(extra))

                if not missing and not extra:
                    st.success("🎉 Perfect! All notes correct. Move to the next measure!")
                elif not missing:
                    st.warning(f"Extra notes (not in score): {', '.join(sorted(extra))}")
                else:
                    st.error(f"Missing: {', '.join(sorted(missing))}")
                    if extra:
                        st.warning(f"Extra (not in score): {', '.join(sorted(extra))}")

        # Render Chat
        st.markdown("---")
        st.markdown("### 💬 Chat with your score")
        if "messages" not in st.session_state:
            st.session_state.messages = []
            
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if prompt := st.chat_input("Ask a theory or fingering question..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
                
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if "qa_chain" in st.session_state:
                        response = st.session_state.chatbot.get_answer(prompt, st.session_state.qa_chain)
                    else:
                        response = "Error: QA Chain not initialized."
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

elif phase == "Phase 3: Real-Time Pitch (Beta)":
    st.header("🎤 Phase 3: Real-Time Pitch Tracker")
    st.caption("Upload a WAV file or record your piano directly to detect the exact notes played.")

    from streamlit_mic_recorder import mic_recorder
    
    col_up, col_rec = st.columns(2)
    with col_up:
        uploaded_audio = st.file_uploader("Upload WAV file", type=["wav"])
    with col_rec:
        st.markdown("<div style='margin-top: 32px;'></div>", unsafe_allow_html=True)
        recorded_audio = mic_recorder(start_prompt="🔴 Start Recording", stop_prompt="⏹️ Stop Recording", key='recorder')

    audio_bytes = None
    audio_name = None
    
    if uploaded_audio is not None:
        audio_bytes = uploaded_audio.getvalue()
        audio_name = uploaded_audio.name
    elif recorded_audio is not None:
        audio_bytes = recorded_audio['bytes']
        # Use a unique name based on id so we re-process when a new recording is made
        audio_name = f"recorded_audio_{recorded_audio['id']}.wav"
    
    if audio_bytes is not None:
        if "processed_audio" not in st.session_state or st.session_state.processed_audio != audio_name:
            with st.spinner("Running pitch detection... this might take a moment"):
                from src.audio.pitch_tracker import PitchTracker
                
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(audio_bytes)
                    tmp_audio_path = tmp.name
                
                try:
                    tracker = PitchTracker()
                    detected = tracker.detect_from_file(tmp_audio_path)
                    st.session_state.detected_notes = detected
                    st.session_state.processed_audio = audio_name
                except Exception as e:
                    st.error(f"Detection failed: {e}")
                    st.session_state.detected_notes = []
                finally:
                    os.remove(tmp_audio_path)
        
        detected = st.session_state.get("detected_notes", [])
        
        if not detected:
            st.warning("No notes detected. Try a recording with clearer piano sounds.")
        else:
            st.success(f"Detected {len(detected)} note(s)!")
            st.markdown("### Detected Notes")
            cols = st.columns(len(detected))
            for i, note in enumerate(detected):
                conf = note["confidence"]
                color = "🟢" if conf > 0.7 else ("🟡" if conf > 0.4 else "🔴")
                cols[i].metric(
                    label=color + " " + note["note"],
                    value=f"MIDI {note['midi']}",
                    delta=f"{conf*100:.0f}% confidence"
                )

            # Cross-phase comparison (only if a score is loaded)
            if "score_metrics" in st.session_state:
                st.markdown("---")
                st.markdown("### 🎼 Compare with Loaded Score")
                st.caption("A score is loaded from Phase 1/2. Enter a measure number to compare its notes against what you just played.")

                measure_num = st.number_input(
                    "Measure number to compare",
                    min_value=1,
                    max_value=st.session_state.score_metrics.get("total_measures", 100),
                    value=1,
                    step=1
                )

                if st.button("Compare Notes"):
                    if "score_file_path" in st.session_state:
                        import music21
                        try:
                            score = music21.converter.parse(st.session_state.score_file_path).stripTies()
                            # Get notes from the specified measure across all parts
                            expected_notes = set()
                            for part in score.parts:
                                for measure in part.getElementsByClass('Measure'):
                                    if measure.number == measure_num:
                                        for el in measure.notes:
                                            if hasattr(el, 'pitch'):
                                                expected_notes.add(el.pitch.name + str(el.pitch.octave))
                                            elif hasattr(el, 'pitches'):
                                                for p in el.pitches:
                                                    expected_notes.add(p.name + str(p.octave))

                            detected_note_names = set(n["note"] for n in detected)

                            correct = expected_notes & detected_note_names
                            missing = expected_notes - detected_note_names
                            extra = detected_note_names - expected_notes

                            col1, col2, col3 = st.columns(3)
                            col1.metric("✅ Correct", len(correct))
                            col2.metric("❌ Missing", len(missing))
                            col3.metric("⚠️ Extra", len(extra))

                            if correct:
                                st.success(f"Correct: {', '.join(sorted(correct))}")
                            if missing:
                                st.error(f"Missing: {', '.join(sorted(missing))}")
                            if extra:
                                st.warning(f"Extra (not in score): {', '.join(sorted(extra))}")
                        except Exception as e:
                            st.error(f"Could not compare: {e}")
                    else:
                        st.info("Score file path not found in session. Please re-upload the score in Phase 1.")
    else:
        st.info("👆 Upload a WAV file above to get started. You can record yourself playing single notes, intervals, or chords.")
