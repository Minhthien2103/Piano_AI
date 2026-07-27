"""
Generate synthetic piano test audio files for pitch tracking validation.
Creates .wav files with known ground truth for F1-score evaluation.
"""
import numpy as np
from scipy.io import wavfile
import os

SR = 22050  # Sample rate
DURATION = 2.0  # seconds per test clip

def midi_to_freq(midi_note):
    """Convert MIDI note number to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))

def generate_piano_tone(freq, duration=DURATION, sr=SR):
    """
    Generate a piano-like tone with harmonics and exponential decay.
    Real piano has strong harmonics — we simulate the first 6.
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Fundamental + harmonics with decreasing amplitude
    harmonic_weights = [1.0, 0.5, 0.3, 0.15, 0.08, 0.04]
    signal = np.zeros_like(t)
    for i, weight in enumerate(harmonic_weights):
        harmonic_freq = freq * (i + 1)
        if harmonic_freq > sr / 2:  # Nyquist limit
            break
        signal += weight * np.sin(2 * np.pi * harmonic_freq * t)
    
    # Exponential decay envelope (like a real piano)
    decay = np.exp(-t * 2.0)
    signal *= decay
    
    # Normalize
    signal = signal / np.max(np.abs(signal)) * 0.8
    return signal

def generate_chord(midi_notes, duration=DURATION, sr=SR):
    """Generate a chord by summing multiple piano tones."""
    signal = np.zeros(int(sr * duration))
    for midi in midi_notes:
        freq = midi_to_freq(midi)
        signal += generate_piano_tone(freq, duration, sr)
    # Normalize
    signal = signal / np.max(np.abs(signal)) * 0.8
    return signal

def save_wav(filename, signal, sr=SR):
    """Save signal as 16-bit WAV."""
    signal_16bit = np.int16(signal * 32767)
    wavfile.write(filename, sr, signal_16bit)
    print(f"  Saved: {filename}")

def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "test_audio")
    os.makedirs(out_dir, exist_ok=True)

    # Note name reference: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, B4=71, C5=72

    print("Generating test audio files...")
    print()

    # --- Test 1: Single Notes ---
    print("Test 1: Single Notes")
    singles = {"C4": 60, "E4": 64, "G4": 67, "A4": 69}
    for name, midi in singles.items():
        signal = generate_piano_tone(midi_to_freq(midi))
        save_wav(os.path.join(out_dir, f"single_{name}.wav"), signal)

    # Sequential single notes (C4 -> E4 -> G4, each 1 second)
    seq = np.concatenate([
        generate_piano_tone(midi_to_freq(60), duration=1.0),
        generate_piano_tone(midi_to_freq(64), duration=1.0),
        generate_piano_tone(midi_to_freq(67), duration=1.0),
    ])
    seq = seq / np.max(np.abs(seq)) * 0.8
    save_wav(os.path.join(out_dir, "single_sequence_C4_E4_G4.wav"), seq)

    print()

    # --- Test 2: Two-Note Intervals ---
    print("Test 2: Two-Note Intervals")
    intervals = {
        "C4_E4": [60, 64],   # Major 3rd
        "E4_G4": [64, 67],   # Minor 3rd
        "C4_G4": [60, 67],   # Perfect 5th
    }
    for name, midis in intervals.items():
        signal = generate_chord(midis)
        save_wav(os.path.join(out_dir, f"interval_{name}.wav"), signal)

    print()

    # --- Test 3: Three/Four-Note Chords ---
    print("Test 3: Chords")
    chords = {
        "C_major_CEG":  [60, 64, 67],       # C major triad
        "C_major_CEGC": [60, 64, 67, 72],   # C major with octave
        "A_minor_ACE":  [57, 60, 64],        # A minor triad
        "F_major_FAC":  [65, 69, 72],        # F major triad
    }
    for name, midis in chords.items():
        signal = generate_chord(midis)
        save_wav(os.path.join(out_dir, f"chord_{name}.wav"), signal)

    print()

    # --- Ground Truth File ---
    ground_truth = {
        "single_C4.wav": ["C4"],
        "single_E4.wav": ["E4"],
        "single_G4.wav": ["G4"],
        "single_A4.wav": ["A4"],
        "interval_C4_E4.wav": ["C4", "E4"],
        "interval_E4_G4.wav": ["E4", "G4"],
        "interval_C4_G4.wav": ["C4", "G4"],
        "chord_C_major_CEG.wav": ["C4", "E4", "G4"],
        "chord_C_major_CEGC.wav": ["C4", "E4", "G4", "C5"],
        "chord_A_minor_ACE.wav": ["A3", "C4", "E4"],
        "chord_F_major_FAC.wav": ["F4", "A4", "C5"],
    }

    gt_path = os.path.join(out_dir, "ground_truth.txt")
    with open(gt_path, "w") as f:
        for filename, notes in ground_truth.items():
            f.write(f"{filename}: {', '.join(notes)}\n")
    print(f"  Saved: {gt_path}")
    print()
    print("Done! All test audio files are in data/test_audio/")

if __name__ == "__main__":
    main()
