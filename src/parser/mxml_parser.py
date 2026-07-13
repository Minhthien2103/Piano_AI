import music21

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
                
                notes_str = " ".join(notes_info)
                if not notes_str:
                    notes_str = "Empty"
                
                # Construct the semantic text chunk for this measure
                chunk_text = f"Piece: {title} by {composer} | Part: {part_name} | Measure: {measure_num} | {ks_str} {ts_str} | Content: {notes_str}"
                
                # Clean up whitespace
                chunk_text = " ".join(chunk_text.split())
                chunks.append(chunk_text)
                
        return chunks
