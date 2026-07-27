import numpy as np
import librosa
from scipy.signal import find_peaks

class PitchTracker:
    """
    Experimental acoustic pitch tracker using Constant-Q Transform and peak detection.
    Optimized for polyphonic piano detection (chords and intervals).
    """
    
    def __init__(self, sr=22050, hop_length=512, fmin='C1', n_bins=84):
        self.sr = sr
        self.hop_length = hop_length
        self.fmin_hz = librosa.note_to_hz(fmin)
        self.n_bins = n_bins

    def _compute_cqt(self, y: np.ndarray) -> np.ndarray:
        """Compute the CQT magnitude spectrogram."""
        C = librosa.cqt(y, sr=self.sr, hop_length=self.hop_length, 
                        n_bins=self.n_bins, fmin=self.fmin_hz)
        return np.abs(C)

    def _filter_harmonics(self, notes: list[dict], tolerance_semitones=1.0) -> list[dict]:
        """Remove notes that are likely harmonics of stronger fundamentals."""
        if len(notes) <= 1:
            return notes
        
        fundamentals = [notes[0]]  # Strongest note is always kept
        
        for candidate in notes[1:]:
            is_harmonic = False
            for fundamental in fundamentals:
                # Check if candidate is a harmonic (2nd, 3rd, 4th, 5th)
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

    def detect_notes(self, y: np.ndarray, threshold_ratio=0.15) -> list[dict]:
        """
        Detect notes from an audio array.
        Returns: [{'note': 'C4', 'midi': 60, 'confidence': 0.85}, ...]
        """
        if len(y) == 0:
            return []
            
        cqt_mag = self._compute_cqt(y)
        
        # Average over time to get overall spectral profile
        spectral_profile = np.mean(cqt_mag, axis=1)
        if np.max(spectral_profile) == 0:
            return []
            
        # Normalize
        spectral_profile = spectral_profile / np.max(spectral_profile)
        
        # Find peaks (min_distance=3 bins ≈ 3 semitones to avoid adjacent smearing)
        peaks, _ = find_peaks(
            spectral_profile, 
            height=threshold_ratio, 
            distance=3,
            prominence=0.05
        )
        
        if len(peaks) == 0:
            return []
        
        cqt_freqs = librosa.cqt_frequencies(n_bins=self.n_bins, fmin=self.fmin_hz)
        
        results = []
        for peak_idx in peaks:
            freq = cqt_freqs[peak_idx]
            note = librosa.hz_to_note(freq)
            midi = librosa.hz_to_midi(freq)
            confidence = spectral_profile[peak_idx]
            
            results.append({
                'note': note,
                'midi': round(float(midi)),
                'freq': float(freq),
                'confidence': float(confidence)
            })
        
        # Sort by confidence (descending)
        results.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Filter harmonic overtones to isolate fundamentals
        return self._filter_harmonics(results)

    def detect_from_file(self, file_path: str) -> list[dict]:
        """Convenience method to load a file and detect notes."""
        y, _ = librosa.load(file_path, sr=self.sr)
        return self.detect_notes(y)
