import streamlit as st
import tempfile
import os
import sys

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.parser.mxml_parser import MusicXMLParser
from src.rag.embeddings import DocumentEmbedder
from src.rag.chatbot import MusicTutorChatbot
from src.omr.omr_runner import OMRProcessor

st.set_page_config(page_title="Piano AI Tutor", page_icon="🎹", layout="wide")

st.title("🎹 Piano RAG Web")
st.markdown("""
Welcome to the Piano AI Tutor! 
This application helps acoustic piano players analyze sheet music and learn music theory.
""")

st.sidebar.title("Navigation")
phase = st.sidebar.radio("Select Phase", [
    "Phase 1: Theory Tutor (RAG)", 
    "Phase 2: OMR Upload", 
    "Phase 3: Real-Time Pitch (Beta)"
])

if phase == "Phase 1: Theory Tutor (RAG)":
    st.header("Phase 1: AI Music Theory Tutor")
    st.info("Upload a MusicXML file to get started.")
    
    uploaded_file = st.file_uploader("Upload MusicXML", type=["xml", "musicxml"])
    
    if uploaded_file is not None:
        if "processed_file" not in st.session_state or st.session_state.processed_file != uploaded_file.name:
            with st.spinner("Processing MusicXML..."):
                # Save to temp file for music21 to parse
                with tempfile.NamedTemporaryFile(delete=False, suffix=".xml") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                try:
                    # 1. Parse
                    st.write("Parsing score...")
                    parser = MusicXMLParser()
                    chunks = parser.parse_to_chunks(tmp_path)
                    
                    # 2. Embed
                    st.write("Embedding score into vector database...")
                    embedder = DocumentEmbedder()
                    vector_store = embedder.embed_chunks(chunks)
                    
                    # 3. Setup QA Chain
                    st.write("Initializing Llama3 chatbot...")
                    chatbot = MusicTutorChatbot(model_name="llama3")
                    st.session_state.qa_chain = chatbot.get_qa_chain(vector_store)
                    st.session_state.chatbot = chatbot
                    
                    st.session_state.processed_file = uploaded_file.name
                    st.session_state.messages = [] # Reset chat
                    st.success(f"Loaded {uploaded_file.name} successfully!")
                except Exception as e:
                    st.error(f"Error processing file: {e}")
                finally:
                    os.remove(tmp_path)
        else:
            st.success(f"Loaded {uploaded_file.name} successfully!")

        st.markdown("### Chat with your score")
         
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

elif phase == "Phase 2: OMR Upload":
    st.header("Phase 2: Optical Music Recognition")
    st.info("Upload a photo of sheet music to digitize and chat with it.")
    
    uploaded_image = st.file_uploader("Upload Sheet Music Image", type=["pdf", "png", "jpg", "jpeg"])
    
    if uploaded_image is not None:
        if "processed_image" not in st.session_state or st.session_state.processed_image != uploaded_image.name:
            with st.spinner("Processing Image/PDF with AI (oemer)... this might take a minute"):
                ext = os.path.splitext(uploaded_image.name)[1].lower()
                if not ext:
                    ext = ".png"
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(uploaded_image.getvalue())
                    img_path = tmp.name
                
                try:
                    # 1. OMR
                    st.write("Running OMR on image...")
                    omr = OMRProcessor()
                    musicxml_path = omr.process_image(img_path)
                    
                    # 2. Parse
                    st.write("Parsing generated score...")
                    parser = MusicXMLParser()
                    chunks = parser.parse_to_chunks(musicxml_path)
                    
                    # 3. Embed
                    st.write("Embedding score into vector database...")
                    embedder = DocumentEmbedder()
                    vector_store = embedder.embed_chunks(chunks)
                    
                    # 4. Setup QA Chain
                    st.write("Initializing chatbot...")
                    chatbot = MusicTutorChatbot(model_name="llama3")
                    st.session_state.qa_chain = chatbot.get_qa_chain(vector_store)
                    st.session_state.chatbot = chatbot
                    
                    st.session_state.processed_image = uploaded_image.name
                    st.session_state.messages = [] # Reset chat
                    st.success(f"Digitized {uploaded_image.name} successfully!")
                except Exception as e:
                    st.error(f"Error processing image: {e}")
                finally:
                    os.remove(img_path)
        else:
            st.success(f"Digitized {uploaded_image.name} successfully!")

        st.markdown("### Chat with your digitized score")
        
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
    st.header("Phase 3: Experimental Real-Time Pitch Tracking")
    st.error("Audio processing is under development.")