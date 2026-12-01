import importlib.util
import os
import tempfile
from typing import Any

import numpy as np

from src.config import (
    PITCH_FRAME_THRESHOLD,
    PITCH_MIN_NOTE_LEN_MS,
    PITCH_ONSET_THRESHOLD,
)

_PITCH_CLASSES_ASCII = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _midi_to_ascii(midi_val: int) -> str:
    octave = (int(midi_val) // 12) - 1
    return f"{_PITCH_CLASSES_ASCII[int(midi_val) % 12]}{octave}"


def clean_detected_notes(
    notes: list[dict[str, Any]],
    merge_gap_sec: float = 0.035,
    min_sustained_sec: float = 0.90,
    suppress_overtones: bool = True,
) -> list[dict[str, Any]]:
    """
    Post-process polyphonic note events to reduce common acoustic piano artifacts:
    1. Re-merge long sustained single notes briefly split across analysis boundaries
       (positive micro-gap in 0.001..0.035s after >=0.9s sustain, without merging legato repeats).
    2. Suppress weak, short-decay octave/twelfth harmonic overtones (+12/+19/+24 semitones).
    """
    if not notes:
        return []

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda x: (float(x["start_time"]), int(x["midi"])),
    )

    # 1. Merge split sustained notes on the same MIDI pitch
    merged: list[dict[str, Any]] = []
    last_by_midi: dict[int, dict[str, Any]] = {}
    for ev in ordered:
        midi = int(ev["midi"])
        start = float(ev["start_time"])
        end = float(ev["end_time"])
        if end <= start:
            end = start + 0.05
        ev["midi"] = midi
        ev["start_time"] = start
        ev["end_time"] = end
        ev["confidence"] = float(ev.get("confidence", 0.0))

        prev = last_by_midi.get(midi)
        if prev is not None:
            gap = start - float(prev["end_time"])
            prev_dur = float(prev["end_time"]) - float(prev["start_time"])
            if 0.001 <= gap <= merge_gap_sec and prev_dur >= min_sustained_sec:
                prev["end_time"] = max(float(prev["end_time"]), end)
                prev["confidence"] = max(float(prev["confidence"]), ev["confidence"])
                continue

        merged.append(ev)
        last_by_midi[midi] = ev

    if not suppress_overtones or len(merged) < 2:
        return merged

    # 2. Suppress weak short-decay harmonic ghosts (+12, +19, +24 above stronger fundamentals)
    by_midi: dict[int, list[dict[str, Any]]] = {}
    for ev in merged:
        by_midi.setdefault(ev["midi"], []).append(ev)

    kept: list[dict[str, Any]] = []
    for ev in merged:
        m = ev["midi"]
        s = ev["start_time"]
        d = ev["end_time"] - s
        c = ev["confidence"]
        is_overtone_ghost = False

        if c <= 0.62 and d <= 0.55:
            for interval in (12, 19, 24):
                for fund in by_midi.get(m - interval, []):
                    fs = fund["start_time"]
                    fd = fund["end_time"] - fs
                    fc = fund["confidence"]
                    if (
                        abs(s - fs) <= 0.06
                        and fc >= c + 0.06
                        and d <= 0.55 * fd
                    ):
                        is_overtone_ghost = True
                        break
                if is_overtone_ghost:
                    break

        if not is_overtone_ghost:
            kept.append(ev)

    kept.sort(key=lambda x: (x["start_time"], x["midi"]))
    return kept


class PitchTracker:
    """
    Acoustic pitch tracker using Spotify's basic-pitch neural network.
    Provides polyphonic piano detection with timestamps and overtone/split cleanup.
    """

    def __init__(self, clean_artifacts: bool = True):
        self.clean_artifacts = clean_artifacts
        self._cached_model: Any = None

    def _get_model(self) -> Any:
        """
        Lazily initialize and cache the basic-pitch Model.
        Prefers the bundled ONNX model when onnxruntime is installed so inference never
        depends on TensorFlow/Keras lazy-loader state (e.g. TF_USE_LEGACY_KERAS conflicts).
        """
        if self._cached_model is not None:
            return self._cached_model

        if importlib.util.find_spec("tf_keras") is None:
            os.environ.pop("TF_USE_LEGACY_KERAS", None)

        from basic_pitch import FilenameSuffix, ICASSP_2022_MODEL_PATH, build_icassp_2022_model_path
        from basic_pitch.inference import Model

        candidates: list[Any] = []
        if importlib.util.find_spec("onnxruntime") is not None:
            onnx_path = build_icassp_2022_model_path(FilenameSuffix.onnx)
            if os.path.exists(onnx_path):
                candidates.append(onnx_path)
        candidates.append(ICASSP_2022_MODEL_PATH)
        tflite_path = build_icassp_2022_model_path(FilenameSuffix.tflite)
        if os.path.exists(tflite_path) and tflite_path not in candidates:
            candidates.append(tflite_path)

        last_err: Exception | None = None
        for cand in candidates:
            try:
                self._cached_model = Model(cand)
                return self._cached_model
            except Exception as exc:
                last_err = exc

        if last_err is not None:
            raise last_err
        return ICASSP_2022_MODEL_PATH

    def detect_notes(self, y: np.ndarray, sr: int = 22050) -> list[dict]:
        """
        Detect notes from an audio array by temporarily saving to a file.
        Returns: [{'note': 'C4', 'midi': 60, 'confidence': 0.85, 'start_time': 0.1, 'end_time': 0.5}, ...]
        """
        if len(y) == 0:
            return []

        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            sf.write(tmp_path, y, sr)
            return self.detect_from_file(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def detect_from_file(self, file_path: str) -> list[dict]:
        """Load a file and detect notes using basic-pitch."""
        if importlib.util.find_spec("tf_keras") is None:
            os.environ.pop("TF_USE_LEGACY_KERAS", None)

        import librosa
        from basic_pitch.inference import predict

        model_obj = self._get_model()
        _, _, note_events = predict(
            file_path,
            model_obj,
            onset_threshold=PITCH_ONSET_THRESHOLD,
            frame_threshold=PITCH_FRAME_THRESHOLD,
            minimum_note_length=PITCH_MIN_NOTE_LEN_MS,
        )

        results = []
        for note in note_events:
            start_time = float(note[0])
            end_time = float(note[1])
            pitch_midi = int(note[2])
            amplitude = float(note[3])

            results.append(
                {
                    "note": _midi_to_ascii(pitch_midi),
                    "midi": pitch_midi,
                    "freq": float(librosa.midi_to_hz(pitch_midi)),
                    "confidence": amplitude,
                    "start_time": start_time,
                    "end_time": end_time,
                }
            )

        results.sort(key=lambda x: (x["start_time"], x["midi"]))
        if self.clean_artifacts:
            return clean_detected_notes(results)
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
