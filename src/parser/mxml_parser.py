import base64
import os
import tempfile
from typing import Any

import music21


def _format_pitch_label(pitch: music21.pitch.Pitch) -> str:
    """Format music21 Pitch cleanly for LLM & UI readability (e.g. 'B-3' -> 'Bb3')."""
    raw = pitch.nameWithOctave
    if not raw:
        return ""
    if raw[-1].isdigit():
        return raw[:-1].replace("-", "b") + raw[-1]
    return raw.replace("-", "b")


def _format_duration_token(quarter_length: float) -> str:
    """Convert quarterLength into a compact rhythmic token (e.g. 1.0 -> 'q', 0.5 -> 'e')."""
    ql = round(float(quarter_length), 4)
    mapping = {
        4.0: "w",
        3.0: "h.",
        2.0: "h",
        1.5: "q.",
        1.0: "q",
        0.75: "e.",
        0.5: "e",
        0.25: "16th",
        0.125: "32nd",
    }
    if ql in mapping:
        return mapping[ql]
    if abs(ql - (1.0 / 3.0)) < 0.02:
        return "e3"
    if abs(ql - (2.0 / 3.0)) < 0.02:
        return "q3"
    return f"{ql:g}b"


def _classify_part_label(part: music21.stream.Part, part_idx: int, total_parts: int) -> str:
    """Infer a clear hand/clef label so LLMs distinguish Right Hand vs Left Hand."""
    clef_label = ""
    for el in part.recurse():
        if isinstance(el, music21.clef.Clef):
            if isinstance(el, music21.clef.TrebleClef) or el.sign == "G":
                clef_label = "Treble"
            elif isinstance(el, music21.clef.BassClef) or el.sign == "F":
                clef_label = "Bass"
            break

    raw_name = (part.partName or "").strip()
    generic_names = {"", "piano", "pno", "unknown part", "right", "left"}

    if total_parts == 2 and raw_name.lower() in generic_names:
        if part_idx == 0:
            hand = "Right Hand (RH)"
        else:
            hand = "Left Hand (LH)"
        return f"{hand}, {clef_label}" if clef_label else hand

    base = raw_name or f"Part {part_idx + 1}"
    return f"{base} ({clef_label})" if clef_label else base


def _iter_measure_voices_or_flat(measure: music21.stream.Measure) -> list[tuple[str | None, list[Any]]]:
    """
    Extract elements per voice inside a measure without dropping polyphonic sub-streams.
    Returns a list of (voice_label_or_none, sorted_notes_and_rests).
    """
    voices = list(measure.voices)
    if not voices:
        elements = sorted(
            list(measure.flatten().notesAndRests),
            key=lambda el: float(el.offset),
        )
        return [(None, elements)]

    grouped: list[tuple[str | None, list[Any]]] = []

    # Direct notes/rests outside explicit Voice wrappers (rare, but possible in mixed streams)
    direct = [
        el for el in measure.notesAndRests
        if not isinstance(el, music21.stream.Voice)
    ]
    if direct:
        grouped.append((
            "Main",
            sorted(direct, key=lambda el: float(el.offset)),
        ))

    for v_idx, voice in enumerate(voices, start=1):
        v_elements = sorted(
            list(voice.flatten().notesAndRests),
            key=lambda el: float(el.offset),
        )
        if v_elements:
            # Skip voices containing solely rests when another pitched voice already exists
            has_pitched = any(el.isNote or el.isChord for el in v_elements)
            if has_pitched or len(voices) == 1:
                v_name = f"Voice {voice.id or v_idx}"
                grouped.append((v_name, v_elements))

    if not grouped:
        elements = sorted(
            list(measure.flatten().notesAndRests),
            key=lambda el: float(el.offset),
        )
        return [(None, elements)]

    return grouped


def _format_element_token(element: Any) -> str:
    """Format a music21 Note, Chord, or Rest with rhythmic duration and tie info."""
    dur = _format_duration_token(element.duration.quarterLength)
    tie_tag = ""
    if getattr(element, "tie", None) is not None and element.tie.type in ("start", "continue"):
        tie_tag = "~"

    if element.isNote:
        return f"{_format_pitch_label(element.pitch)}({dur}{tie_tag})"
    if element.isChord:
        chord_notes = ",".join(_format_pitch_label(n.pitch) for n in element.notes)
        return f"Chord({chord_notes})({dur}{tie_tag})"
    if element.isRest:
        return f"Rest({dur})"
    return ""


class MusicXMLParser:
    def __init__(self):
        pass

    def parse_score(self, file_path: str) -> music21.stream.Score:
        """Parse a MusicXML/.mxl file once into a music21 Score."""
        try:
            return music21.converter.parse(file_path)
        except Exception as e:
            raise ValueError(f"Failed to parse MusicXML: {e}")

    def parse_to_rag_documents(
        self,
        file_path: str,
        score: music21.stream.Score | None = None,
        analysis: dict[str, Any] | None = None,
        roll_data: dict[str, Any] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        Build a Global Score Summary and unified per-measure RAG documents (RH + LH together,
        preserving all polyphonic voices, rhythmic durations, running key/time/tempo, and metadata).
        """
        if score is None:
            score = self.parse_score(file_path)

        title = (
            score.metadata.title
            if (score.metadata and score.metadata.title and score.metadata.title != "Music21 Fragment")
            else os.path.splitext(os.path.basename(file_path))[0]
        )
        composer = (
            score.metadata.composer
            if (score.metadata and score.metadata.composer)
            else "Unknown"
        )

        # Global defaults tracked chronologically across parts
        default_tempo = int(roll_data.get("tempo_bpm", 120)) if roll_data else 120
        default_time = str(roll_data.get("time_signature", "4/4")) if roll_data else "4/4"
        if not roll_data:
            for el in score.recurse():
                if isinstance(el, music21.tempo.MetronomeMark) and el.number:
                    default_tempo = int(el.number)
                    break
            for el in score.recurse():
                if isinstance(el, music21.meter.TimeSignature):
                    default_time = el.ratioString
                    break

        parts = list(score.parts)
        total_parts = len(parts)
        measures_map: dict[int, dict[str, Any]] = {}

        for part_idx, part in enumerate(parts):
            hand_label = _classify_part_label(part, part_idx, total_parts)
            running_key = ""
            running_time = default_time
            running_tempo = default_tempo

            for m_fallback_idx, measure in enumerate(part.getElementsByClass("Measure"), start=1):
                m_num = int(measure.number) if measure.number is not None else m_fallback_idx

                key_sigs = measure.getElementsByClass("KeySignature")
                if key_sigs:
                    k_obj = key_sigs[0].asKey()
                    running_key = f"{k_obj.tonic.name.replace('-', 'b')} {k_obj.mode}"

                time_sigs = measure.getElementsByClass("TimeSignature")
                if time_sigs:
                    running_time = time_sigs[0].ratioString

                tempos = measure.getElementsByClass("MetronomeMark")
                if tempos and tempos[0].number:
                    running_tempo = int(tempos[0].number)

                voice_groups = _iter_measure_voices_or_flat(measure)
                voice_strs = []
                for v_label, elements in voice_groups:
                    tokens = [t for t in (_format_element_token(el) for el in elements) if t]
                    content = " ".join(tokens) if tokens else "Empty"
                    if v_label:
                        voice_strs.append(f"[{v_label}] {content}")
                    else:
                        voice_strs.append(content)

                entry = measures_map.setdefault(
                    m_num,
                    {
                        "measure": m_num,
                        "key": running_key,
                        "time_signature": running_time,
                        "tempo_bpm": running_tempo,
                        "parts": [],
                    },
                )
                if running_key and not entry["key"]:
                    entry["key"] = running_key
                entry["parts"].append(f"{hand_label}: {' | '.join(voice_strs)}")

        # Fill global analyzed key if no explicit KeySignature existed
        analyzed_key = ""
        if analysis and analysis.get("metrics", {}).get("key"):
            analyzed_key = str(analysis["metrics"]["key"]).replace("-", "b")

        documents: list[dict[str, Any]] = []
        for m_num in sorted(measures_map.keys()):
            item = measures_map[m_num]
            effective_key = item["key"] or analyzed_key or "Unspecified"
            header = (
                f"Piece: {title} | Measure: {m_num} | Key: {effective_key} | "
                f"Time: {item['time_signature']} | Tempo: {item['tempo_bpm']} BPM"
            )
            body = "\n".join(item["parts"])
            documents.append(
                {
                    "text": f"{header}\n{body}",
                    "metadata": {
                        "measure": m_num,
                        "chunk_type": "measure",
                        "key": effective_key,
                        "time_signature": item["time_signature"],
                        "tempo_bpm": item["tempo_bpm"],
                    },
                }
            )

        # Build Global Summary (always passed to the LLM for whole-piece questions)
        metrics = (analysis or {}).get("metrics", {})
        hardest = (analysis or {}).get("hardest_measures", [])
        summary_lines = [
            f"Piece: {title} | Composer: {composer}",
            (
                f"Key: {analyzed_key or metrics.get('key', 'Unknown')} | "
                f"Time Signature: {metrics.get('time_signature', default_time)} | "
                f"Tempo: {metrics.get('tempo', default_tempo)} BPM | "
                f"Total Measures: {len(measures_map) or metrics.get('total_measures', 0)} | "
                f"Parts/Staves: {total_parts}"
            ),
        ]
        if metrics:
            summary_lines.append(
                f"Difficulty Overall: {metrics.get('overall', '?')}/10 "
                f"(Key: {metrics.get('key_complexity', '?')}, "
                f"Rhythm: {metrics.get('rhythmic_complexity', '?')}, "
                f"Chords: {metrics.get('chord_density', '?')}, "
                f"Hand Span: {metrics.get('hand_span', '?')}, "
                f"Note Density: {metrics.get('note_density', '?')}, "
                f"Range: {metrics.get('range', '?')})"
            )
        if hardest:
            hard_str = "; ".join(
                f"M{h['measure']} ({h['part']}, score {h['difficulty']}: {', '.join(h['reasons'])})"
                for h in hardest
            )
            summary_lines.append(f"Hardest Measures: {hard_str}")

        global_summary = "\n".join(summary_lines)
        return global_summary, documents

    def parse_to_chunks(
        self,
        file_path: str,
        score: music21.stream.Score | None = None,
    ) -> list[str]:
        """
        Backward-compatible wrapper returning formatted measure text chunks.
        """
        _, docs = self.parse_to_rag_documents(file_path, score=score)
        return [d["text"] for d in docs]

    def parse_to_roll(
        self,
        file_path: str,
        fix_omr_lh_octave: bool = False,
        score: music21.stream.Score | None = None,
    ) -> dict:
        """
        Parses a MusicXML file into a piano roll data structure for visualization.
        Flattens polyphonic voices inside each measure so secondary voices are preserved.
        """
        base_score = score if score is not None else self.parse_score(file_path)
        try:
            roll_score = base_score.stripTies()
        except Exception as e:
            raise ValueError(f"Failed to process ties in MusicXML: {e}")

        # Extract tempo
        tempo_bpm = 120
        for el in roll_score.recurse():
            if isinstance(el, music21.tempo.MetronomeMark) and el.number:
                tempo_bpm = int(el.number)
                break

        # Extract time signature
        time_sig = "4/4"
        for el in roll_score.recurse():
            if isinstance(el, music21.meter.TimeSignature):
                time_sig = el.ratioString
                break

        notes = []
        total_beats = 0.0

        for part_idx, part in enumerate(roll_score.parts):
            for m_fallback_idx, measure in enumerate(part.getElementsByClass("Measure"), start=1):
                measure_num = int(measure.number) if measure.number is not None else m_fallback_idx
                measure_offset = float(measure.offset)

                # Flatten Voices inside the measure so secondary voices (e.g. voice 2/6) are never dropped
                for element in measure.flatten().notesAndRests:
                    start_beat = measure_offset + float(element.offset)
                    duration_beats = float(element.duration.quarterLength)

                    if element.isNote:
                        midi_val = int(element.pitch.midi)
                        note_str = element.nameWithOctave
                        if fix_omr_lh_octave and part_idx == 1 and element.pitch.octave is not None:
                            shifted = music21.pitch.Pitch(midi=max(21, midi_val - 24))
                            midi_val = int(shifted.midi)
                            note_str = shifted.nameWithOctave
                        notes.append({
                            "note": note_str,
                            "midi": midi_val,
                            "start_beat": start_beat,
                            "duration_beats": duration_beats,
                            "part_index": part_idx,
                            "measure": measure_num,
                        })
                    elif element.isChord:
                        for n in element.notes:
                            midi_val = int(n.pitch.midi)
                            note_str = n.nameWithOctave
                            if fix_omr_lh_octave and part_idx == 1 and n.pitch.octave is not None:
                                shifted = music21.pitch.Pitch(midi=max(21, midi_val - 24))
                                midi_val = int(shifted.midi)
                                note_str = shifted.nameWithOctave
                            notes.append({
                                "note": note_str,
                                "midi": midi_val,
                                "start_beat": start_beat,
                                "duration_beats": duration_beats,
                                "part_index": part_idx,
                                "measure": measure_num,
                            })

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
        Converts a MusicXML file to MIDI and returns the bytes as a base64 string.
        """
        score = self.parse_score(file_path)

        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            score.write("midi", fp=tmp_path)
            with open(tmp_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
