import numpy as np
import librosa
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH
import os
import tempfile
import soundfile as sf
from src.config import (
    PITCH_ONSET_THRESHOLD,
    PITCH_FRAME_THRESHOLD,
    PITCH_MIN_NOTE_LEN_MS,
)

class PitchTracker:
    """
    Acoustic pitch tracker using Spotify's basic-pitch neural network.
    Provides high-accuracy polyphonic piano detection with timestamps.
    """
    
    def __init__(self):
        # basic-pitch automatically handles parameters internally
        pass

    def detect_notes(self, y: np.ndarray, sr: int = 22050) -> list[dict]:
        """
        Detect notes from an audio array by temporarily saving to a file.
        Returns: [{'note': 'C4', 'midi': 60, 'confidence': 0.85, 'start_time': 0.1, 'end_time': 0.5}, ...]
        """
        if len(y) == 0:
            return []
            
        # basic-pitch's predict() expects a file path. 
        # We write the numpy array to a temporary WAV file.
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name
            
        try:
            sf.write(tmp_path, y, sr)
            return self.detect_from_file(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def detect_from_file(self, file_path: str) -> list[dict]:
        """Load a file and detect notes using basic-pitch."""
        # Run inference
        model_output, midi_data, note_events = predict(
            file_path,
            ICASSP_2022_MODEL_PATH,
            onset_threshold=PITCH_ONSET_THRESHOLD,
            frame_threshold=PITCH_FRAME_THRESHOLD,
            minimum_note_length=PITCH_MIN_NOTE_LEN_MS,
        )
        
        results = []
        for note in note_events:
            start_time = note[0]
            end_time = note[1]
            pitch_midi = note[2]
            amplitude = note[3]
            
            # Map MIDI to note name (e.g. 60 -> C4)
            note_name = librosa.midi_to_note(pitch_midi)
            freq = librosa.midi_to_hz(pitch_midi)
            
            results.append({
                'note': note_name,
                'midi': pitch_midi,
                'freq': float(freq),
                'confidence': float(amplitude),
                'start_time': float(start_time),
                'end_time': float(end_time)
            })
            
        # Sort by start_time so they are chronological
        results.sort(key=lambda x: x['start_time'])
        
        return results

if __name__ == "__main__":
    import glob
    
    # Path to test_audio directory relative to this script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    test_audio_dir = os.path.abspath(os.path.join(current_dir, "../../data/audio/test"))
    
    if not os.path.exists(test_audio_dir):
        print(f"Test audio directory not found: {test_audio_dir}")
        exit(1)
        
    wav_files = glob.glob(os.path.join(test_audio_dir, "*.wav"))
    if not wav_files:
        print(f"No WAV files found in {test_audio_dir}")
        exit(1)
        
    print(f"Found {len(wav_files)} WAV files. Running basic-pitch detection...")
    
    tracker = PitchTracker()
    report_path = os.path.join(test_audio_dir, "basic_pitch_report.txt")
    
    with open(report_path, "w", encoding="utf-8") as report:
        report.write("basic-pitch Detection Report\n")
        report.write("============================\n\n")
        
        for wav_file in sorted(wav_files):
            file_name = os.path.basename(wav_file)
            print(f"Processing {file_name}...")
            
            report.write(f"File: {file_name}\n")
            
            try:
                detected_notes = tracker.detect_from_file(wav_file)
                if not detected_notes:
                    report.write("  -> No notes detected.\n")
                else:
                    for n in detected_notes:
                        note = n['note']
                        conf = n['confidence']
                        start = n['start_time']
                        end = n['end_time']
                        report.write(f"  -> {note:3s} (MIDI {n['midi']:2d}) | Conf: {conf:.2f} | Time: {start:.2f}s - {end:.2f}s\n")
            except Exception as e:
                report.write(f"  -> Error processing: {e}\n")
                
            report.write("\n")
            
    print(f"Done! Report saved to {report_path}")
