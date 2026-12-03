import music21
import statistics

class DifficultyScorer:
    """Analyzes a MusicXML file and produces difficulty metrics on a 1-10 scale."""

    def __init__(self):
        self.weights = {
            "key_complexity": 0.10,
            "rhythmic_complexity": 0.25,
            "chord_density": 0.20,
            "hand_span": 0.20,
            "note_density": 0.15,
            "range": 0.10,
        }

    def analyze(self, file_path: str, score: music21.stream.Score | None = None) -> dict:
        """Analyze a MusicXML/.mxl file (or pre-parsed Score) and return difficulty metrics."""
        if score is None:
            score = music21.converter.parse(file_path)
        
        metrics = {
            "key_complexity": self._key_complexity(score),
            "rhythmic_complexity": self._rhythmic_complexity(score),
            "chord_density": self._chord_density(score),
            "hand_span": self._hand_span(score),
            "note_density": self._note_density(score),
            "range": self._pitch_range(score),
        }

        # Weighted overall score
        overall = sum(metrics[k] * self.weights[k] for k in self.weights)
        metrics["overall"] = round(min(max(overall, 1), 10), 1)

        # Extract metadata
        metrics["key"] = self._get_key(score)
        metrics["time_signature"] = self._get_time_sig(score)
        metrics["tempo"] = self._get_tempo(score)
        metrics["total_measures"] = self._count_measures(score)

        return metrics

    def _get_key(self, score) -> str:
        key = score.analyze('key')
        return f"{key.tonic.name} {key.mode}" if key else "Unknown"

    def _get_time_sig(self, score) -> str:
        for el in score.recurse():
            if isinstance(el, music21.meter.TimeSignature):
                return el.ratioString
        return "4/4"

    def _get_tempo(self, score) -> int:
        for el in score.recurse():
            if isinstance(el, music21.tempo.MetronomeMark):
                return int(el.number)
        return 120  # default assumption

    def _count_measures(self, score) -> int:
        max_measures = 0
        for part in score.parts:
            measures = part.getElementsByClass('Measure')
            max_measures = max(max_measures, len(measures))
        return max_measures

    # --- Individual Metrics (each returns 1-10) ---

    def _key_complexity(self, score) -> float:
        """More sharps/flats = harder. 0 sharps/flats = 1, 7 = 10."""
        for el in score.recurse():
            if isinstance(el, music21.key.KeySignature):
                sharps = abs(el.sharps)
                return min(1 + sharps * 1.3, 10)
        return 1.0

    def _rhythmic_complexity(self, score) -> float:
        """Variety and speed of note durations. More 16ths/32nds = harder."""
        durations = []
        for note in score.recurse().notes:
            durations.append(note.duration.quarterLength)
        
        if not durations:
            return 1.0

        # Count fast notes (16th = 0.25, 32nd = 0.125)
        fast_count = sum(1 for d in durations if d <= 0.25)
        fast_ratio = fast_count / len(durations)
        
        # Count unique duration types (more variety = harder)
        unique_durations = len(set(round(d, 4) for d in durations))
        variety_score = min(unique_durations / 3, 1.0)  # normalize: 3+ types = max

        raw = (fast_ratio * 7) + (variety_score * 3)
        return round(min(max(raw, 1), 10), 1)

    def _chord_density(self, score) -> float:
        """Average notes per chord. More notes per chord = harder."""
        chord_sizes = []
        for el in score.recurse():
            if isinstance(el, music21.chord.Chord):
                chord_sizes.append(len(el.notes))

        if not chord_sizes:
            return 1.0
        
        avg = statistics.mean(chord_sizes)
        # 2 notes = easy(2), 3 notes = medium(5), 4+ = hard(8+)
        raw = (avg - 1) * 3
        return round(min(max(raw, 1), 10), 1)

    def _hand_span(self, score) -> float:
        """Max interval within chords. Large stretches = harder."""
        max_span = 0
        for el in score.recurse():
            if isinstance(el, music21.chord.Chord) and len(el.notes) >= 2:
                pitches = sorted([n.pitch.midi for n in el.notes])
                span = pitches[-1] - pitches[0]
                max_span = max(max_span, span)
        
        # 5 semitones (4th) = easy, 12 (octave) = medium, 17+ (10th+) = hard
        if max_span <= 5:
            return 2.0
        elif max_span <= 12:
            return round(2 + (max_span - 5) * 0.6, 1)
        else:
            return round(min(6.2 + (max_span - 12) * 0.8, 10), 1)

    def _note_density(self, score) -> float:
        """Notes per measure across the full score. More notes per measure = harder."""
        measure_totals: dict[int, int] = {}
        for part in score.parts:
            for m in part.getElementsByClass('Measure'):
                measure_totals[m.number] = measure_totals.get(m.number, 0) + len(m.flatten().notes)
        if measure_totals:
            avg = statistics.mean(measure_totals.values())
            # 4 notes/measure = easy(3), 8 = medium(5), 16+ = hard(9+)
            raw = 1 + (avg / 2)
            return round(min(max(raw, 1), 10), 1)
        return 1.0

    def _pitch_range(self, score) -> float:
        """Total pitch range used. Wider range = harder."""
        midi_pitches = []
        for note in score.recurse().notes:
            if hasattr(note, 'pitch'):
                midi_pitches.append(note.pitch.midi)
            elif hasattr(note, 'pitches'):
                for p in note.pitches:
                    midi_pitches.append(p.midi)
        
        if not midi_pitches:
            return 1.0
        
        pitch_range = max(midi_pitches) - min(midi_pitches)
        # 12 semitones (1 octave) = easy, 24 (2 oct) = medium, 48+ (4 oct) = hard
        raw = 1 + (pitch_range / 6)
        return round(min(max(raw, 1), 10), 1)
