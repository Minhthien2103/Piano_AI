"""
Phase 3: Pitch Tracking Research Prototype

This script validates the CQT + NMF pipeline for acoustic piano pitch detection.
It evaluates performance on synthetic test audio with known ground truth.
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from sklearn.decomposition import NMF

# --- Configuration ---
SR = 22050
HOP_LENGTH = 512
N_BINS = 84       # 7 octaves * 12 semitones
FMIN = librosa.note_to_hz('C1')

# Paths relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')
FIGURES_DIR = os.path.join(DATA_DIR, 'figures')
TEST_AUDIO_DIR = os.path.join(DATA_DIR, 'test_audio')


# --- Core Algorithms ---

def compute_cqt(y, sr=SR, hop_length=HOP_LENGTH, n_bins=N_BINS, fmin=FMIN):
    """Compute the Constant-Q Transform magnitude spectrogram."""
    C = librosa.cqt(y, sr=sr, hop_length=hop_length, n_bins=n_bins, fmin=fmin)

    return np.abs(C)


def apply_nmf(cqt_mag, n_components=3):
    """Apply NMF to decompose the CQT magnitude matrix."""
    model = NMF(n_components=n_components, init='random', random_state=42, max_iter=500)
    W = model.fit_transform(cqt_mag)  # spectral templates (n_bins × n_components)
    H = model.components_             # activations (n_components × n_frames)
    return W, H, model


def _filter_harmonics(notes, tolerance_semitones=1.0):
    """Remove notes that are likely harmonics of stronger fundamentals."""
    if len(notes) <= 1:
        return notes
    
    fundamentals = [notes[0]]  # Strongest note is always kept
    
    for candidate in notes[1:]:
        is_harmonic = False
        for fundamental in fundamentals:
            for harmonic_ratio in [2, 3, 4, 5]:
                expected_midi = fundamental['midi'] + 12 * np.log2(harmonic_ratio)
                if abs(candidate['midi'] - expected_midi) <= tolerance_semitones:
                    is_harmonic = True
                    break
            if is_harmonic:
                break
        
        if not is_harmonic:
            fundamentals.append(candidate)
    
    return fundamentals


def detect_notes_from_cqt(cqt_mag, sr=SR, n_bins=N_BINS, fmin=FMIN, 
                           threshold_ratio=0.15, min_distance=3):
    """Detect notes from a CQT magnitude matrix using peak detection."""
    spectral_profile = np.mean(cqt_mag, axis=1)
    if np.max(spectral_profile) > 0:
        spectral_profile = spectral_profile / np.max(spectral_profile)
    
    peaks, _ = find_peaks(
        spectral_profile, 
        height=threshold_ratio, 
        distance=min_distance,
        prominence=0.05
    )
    
    if len(peaks) == 0:
        return []
    
    cqt_freqs = librosa.cqt_frequencies(n_bins=n_bins, fmin=fmin)
    results = []
    
    for peak_idx in peaks:
        freq = cqt_freqs[peak_idx]
        results.append({
            'note': librosa.hz_to_note(freq),
            'midi': round(float(librosa.hz_to_midi(freq))),
            'freq': float(freq),
            'confidence': float(spectral_profile[peak_idx]),
            'bin': int(peak_idx)
        })
    
    results.sort(key=lambda x: x['confidence'], reverse=True)
    
    return _filter_harmonics(results)


def detect_notes_from_file(file_path, sr=SR):
    """Convenience method to load file and detect notes."""
    y, _ = librosa.load(file_path, sr=sr)
    cqt_mag = compute_cqt(y, sr=sr)

    return detect_notes_from_cqt(cqt_mag, sr=sr)


def plot_waveform(file_path):
    """Plot the raw waveform of an audio file."""
    y, sr = librosa.load(file_path, sr=SR)
    
    plt.figure(figsize=(12, 3))
    librosa.display.waveshow(y, sr=sr)
    plt.title(f'Waveform: {os.path.basename(file_path)}')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.tight_layout()
    
    out_path = os.path.join(FIGURES_DIR, 'plots_waveform.png')
    plt.savefig(out_path, dpi=100)
    print(f"Saved plot: {out_path}")
    plt.close()


def plot_cqt_spectrogram(file_path):
    """Plot the Constant-Q Transform spectrogram of an audio file."""
    y, sr = librosa.load(file_path, sr=SR)
    C_mag = compute_cqt(y, sr=sr)
    
    plt.figure(figsize=(12, 6))
    librosa.display.specshow(
        librosa.amplitude_to_db(C_mag, ref=np.max),
        sr=sr, hop_length=HOP_LENGTH, x_axis='time', y_axis='cqt_hz',
        fmin=FMIN, cmap='magma'
    )
    plt.colorbar(format='%+2.0f dB')
    plt.title(f'CQT Spectrogram: {os.path.basename(file_path)}')
    plt.tight_layout()
    
    out_path = os.path.join(FIGURES_DIR, f'plots_cqt_{os.path.basename(file_path)}.png')
    plt.savefig(out_path, dpi=100)
    print(f"Saved plot: {out_path}")
    plt.close()


def plot_nmf_templates(file_path):
    """Decompose audio into 3 NMF templates and plot them."""
    y, sr = librosa.load(file_path, sr=SR)
    C_mag = compute_cqt(y, sr=sr)
    W, H, _ = apply_nmf(C_mag, n_components=3)
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    cqt_freqs = librosa.cqt_frequencies(n_bins=N_BINS, fmin=FMIN)
    
    for i in range(3):
        axes[i].plot(cqt_freqs, W[:, i], color=f'C{i}')
        axes[i].set_ylabel(f'Component {i+1}')
        axes[i].set_xlim(0, 2000)  # Focus on 0-2000 Hz
        
        peak_bin = np.argmax(W[:, i])
        peak_freq = cqt_freqs[peak_bin]
        peak_note = librosa.hz_to_note(peak_freq)
        axes[i].axvline(peak_freq, color='red', linestyle='--', alpha=0.7)
        axes[i].set_title(f'Component {i+1}: Peak at {peak_freq:.1f} Hz ({peak_note})')
    
    axes[-1].set_xlabel('Frequency (Hz)')
    plt.suptitle(f'NMF Spectral Templates for {os.path.basename(file_path)}', fontsize=14)
    plt.tight_layout()
    
    out_path = os.path.join(FIGURES_DIR, 'plots_nmf_templates.png')
    plt.savefig(out_path, dpi=100)
    print(f"Saved plot: {out_path}")
    plt.close()


def compute_f1(detected_notes, ground_truth_notes, tolerance_semitones=1):
    """Compute precision, recall, and F1 for detected vs ground truth notes."""
    detected_midis = set(n['midi'] for n in detected_notes)
    truth_midis = set(int(librosa.note_to_midi(n)) for n in ground_truth_notes)
    
    tp = 0
    matched_truth = set()
    for d in detected_midis:
        for t in truth_midis:
            if abs(d - t) <= tolerance_semitones and t not in matched_truth:
                tp += 1
                matched_truth.add(t)
                break
    
    fp = len(detected_midis) - tp
    fn = len(truth_midis) - tp
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': round(precision, 3),
        'recall': round(recall, 3),
        'f1': round(f1, 3),
        'detected': [n['note'] for n in detected_notes],
        'expected': list(ground_truth_notes),
    }


def run_evaluation():
    """Run full F1-score evaluation against synthetic ground truth."""
    GROUND_TRUTH = {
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
    
    print("\n" + "=" * 70)
    print("F1-SCORE EVALUATION")
    print("=" * 70)
    
    category_results = {"single": [], "interval": [], "chord": []}
    
    for filename, truth in GROUND_TRUTH.items():
        filepath = os.path.join(TEST_AUDIO_DIR, filename)
        if not os.path.exists(filepath):
            print(f"  SKIP: {filename} not found")
            continue
        
        detected = detect_notes_from_file(filepath)
        metrics = compute_f1(detected, truth)
        
        if filename.startswith("single"):
            category_results["single"].append(metrics)
        elif filename.startswith("interval"):
            category_results["interval"].append(metrics)
        else:
            category_results["chord"].append(metrics)
        
        status = "✅" if metrics['f1'] >= 0.8 else ("⚠️" if metrics['f1'] >= 0.5 else "❌")
        print(f"\n{status} {filename}")
        print(f"   Expected:  {metrics['expected']}")
        print(f"   Detected:  {metrics['detected']}")
        print(f"   Precision: {metrics['precision']:.3f} | Recall: {metrics['recall']:.3f} | F1: {metrics['f1']:.3f}")
    
    print("\n" + "=" * 70)
    print("SUMMARY BY CATEGORY")
    print("=" * 70)
    
    for category, results in category_results.items():
        if not results:
            continue
        avg_f1 = np.mean([r['f1'] for r in results])
        
        if avg_f1 >= 0.8:
            verdict = "✅ PASS"
        elif avg_f1 >= 0.6:
            verdict = "⚠️ PARTIAL"
        else:
            verdict = "❌ FAIL"
        
        print(f"{category.upper()} NOTES: Avg F1: {avg_f1:.3f} -> {verdict}")


def main():
    """Main execution block."""
    print("Running Pitch Tracking Research Prototype...\n")
    
    c4_path = os.path.join(TEST_AUDIO_DIR, 'single_C4.wav')
    chord_path = os.path.join(TEST_AUDIO_DIR, 'chord_C_major_CEG.wav')
    
    if os.path.exists(c4_path):
        plot_waveform(c4_path)
        plot_cqt_spectrogram(c4_path)
    
    if os.path.exists(chord_path):
        plot_cqt_spectrogram(chord_path)
        plot_nmf_templates(chord_path)
        
    run_evaluation()

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    
    main()
