import music21
import base64
import os
import tempfile


class MusicXMLParser:
    def __init__(self):
        pass

    def parse_to_chunks(self, file_path: str) -> list[str]:
        """
        Parses a MusicXML file into semantic text chunks (one per measure per part).
        """
        try:
            score = music21.converter.parse(file_path)
        except Exception as e:
            raise ValueError(f"Failed to parse MusicXML: {e}")

        chunks = []

        # Extract global metadata
        title = score.metadata.title if (score.metadata and score.metadata.title) else "Unknown Title"
        composer = score.metadata.composer if (score.metadata and score.metadata.composer) else "Unknown Composer"

        # Iterate over musical parts (e.g., Right Hand, Left Hand, or different instruments)
        for part in score.parts:
            part_name = part.partName if part.partName else "Unknown Part"

            # Iterate over measures in this part
            for measure in part.getElementsByClass('Measure'):
                measure_num = measure.number
                notes_info = []

                # Extract Key and Time Signatures if present
                key_sigs = measure.getElementsByClass('KeySignature')
                time_sigs = measure.getElementsByClass('TimeSignature')

                ks_str = f"Key: {key_sigs[0].asKey().name}" if key_sigs else ""
                ts_str = f"Time: {time_sigs[0].ratioString}" if time_sigs else ""

                # Extract notes, chords, and rests
                for element in measure.notesAndRests:
                    if element.isNote:
                        notes_info.append(element.nameWithOctave)
                    elif element.isChord:
                        chord_notes = [n.nameWithOctave for n in element.notes]
                        notes_info.append(f"Chord({','.join(chord_notes)})")
                    elif element.isRest:
                        notes_info.append("Rest")

                notes_str = " ".join(notes_info) if notes_info else "Empty"
                chunk_text = f"Piece: {title} by {composer} | Part: {part_name} | Measure: {measure_num} | {ks_str} {ts_str} | Content: {notes_str}"
                chunks.append(" ".join(chunk_text.split()))

        return chunks

    def parse_to_roll(self, file_path: str, fix_omr_lh_octave: bool = False) -> dict:
        """
        Parses a MusicXML file into a piano roll data structure for visualization.

        Returns:
            {
                "notes": [{"note", "midi", "start_beat", "duration_beats", "part_index", "measure"}, ...],
                "tempo_bpm": int,
                "time_signature": str,
                "total_beats": float,
            }
        """
        try:
            score = music21.converter.parse(file_path).stripTies()
        except Exception as e:
            raise ValueError(f"Failed to parse MusicXML: {e}")

        # Extract tempo
        tempo_bpm = 120
        for el in score.recurse():
            if isinstance(el, music21.tempo.MetronomeMark):
                tempo_bpm = int(el.number)
                break

        # Extract time signature
        time_sig = "4/4"
        for el in score.recurse():
            if isinstance(el, music21.meter.TimeSignature):
                time_sig = el.ratioString
                break

        notes = []
        total_beats = 0.0

        for part_idx, part in enumerate(score.parts):
            for measure in part.getElementsByClass('Measure'):
                measure_num = measure.number
                measure_offset = float(measure.offset)

                for element in measure.notesAndRests:
                    start_beat = measure_offset + float(element.offset)
                    duration_beats = float(element.duration.quarterLength)

                    if element.isNote:
                        if fix_omr_lh_octave and part_idx == 1 and element.pitch.octave is not None:
                            element.pitch.octave -= 2
                        notes.append({
                            "note": element.nameWithOctave,
                            "midi": element.pitch.midi,
                            "start_beat": start_beat,
                            "duration_beats": duration_beats,
                            "part_index": part_idx,
                            "measure": measure_num,
                        })
                    elif element.isChord:
                        for n in element.notes:
                            if fix_omr_lh_octave and part_idx == 1 and n.pitch.octave is not None:
                                n.pitch.octave -= 2
                            notes.append({
                                "note": n.nameWithOctave,
                                "midi": n.pitch.midi,
                                "start_beat": start_beat,
                                "duration_beats": duration_beats,
                                "part_index": part_idx,
                                "measure": measure_num,
                            })
                    # Rests are implicit gaps — not added to the roll

                    end_beat = start_beat + duration_beats
                    if end_beat > total_beats:
                        total_beats = end_beat

        return {
            "notes": notes,
            "tempo_bpm": tempo_bpm,
            "time_signature": time_sig,
            "total_beats": total_beats,
        }

    def get_midi_base64(self, file_path: str) -> str:
        """
        Converts a MusicXML file to MIDI and returns the bytes as a base64 string
        for embedding directly in an HTML/JS component.
        """
        try:
            score = music21.converter.parse(file_path)
        except Exception as e:
            raise ValueError(f"Failed to parse MusicXML: {e}")

        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            score.write('midi', fp=tmp_path)
            with open(tmp_path, 'rb') as f:
                return base64.b64encode(f.read()).decode('utf-8')
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
