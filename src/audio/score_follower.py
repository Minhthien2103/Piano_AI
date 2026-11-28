import numpy as np
import librosa

class ScoreFollower:
    """
    Uses Dynamic Time Warping (DTW) to align played audio notes with the sheet music.
    """
    def __init__(self):
        pass

    def find_target_measure(self, detected_notes: list[dict], roll_data: dict) -> int:
        """
        Finds the measure in the sheet music that best matches the sequence of detected notes.
        
        Args:
            detected_notes: Output from PitchTracker (list of dicts with 'midi', 'start_time')
            roll_data: Output from MusicXMLParser (dict with 'notes')
            
        Returns:
            The measure number (int) that is the best match.
        """
        if not detected_notes or not roll_data or not roll_data.get("notes"):
            return 1
            
        # 1. Extract chronological sequence of MIDI pitches from detected audio
        # Sort by start_time to preserve temporal order
        detected_sorted = sorted(detected_notes, key=lambda x: x["start_time"])
        detected_sequence = np.array([n["midi"] for n in detected_sorted])
        
        # 2. Group sheet music notes by measure
        measures = {}
        for note in roll_data["notes"]:
            m = note["measure"]
            # Ignore measures <= 0 (sometimes anacrusis/pickup measures are 0, but we'll include them if present)
            if m not in measures:
                measures[m] = []
            measures[m].append(note)
            
        best_measure = 1
        min_distance = float('inf')
        
        # 3. Compute DTW distance for each measure
        for m, m_notes in measures.items():
            # Sort sheet music notes by start_beat
            sorted_m_notes = sorted(m_notes, key=lambda x: (x["start_beat"], x["midi"]))
            m_sequence = np.array([n["midi"] for n in sorted_m_notes])
            
            if len(m_sequence) == 0:
                continue
                
            # Compute alignment distance using librosa (iterative, avoids RecursionError on long sequences)
            # librosa expects shape (features, time) -> (1, N)
            X = detected_sequence.reshape(1, -1)
            Y = m_sequence.reshape(1, -1)
            
            # Returns cumulative cost matrix D and warp path wp
            D, wp = librosa.sequence.dtw(X, Y, metric='euclidean')
            distance = D[-1, -1]
            
            # Normalize distance by the length of the sequences so longer measures aren't penalized
            # Length of path is a good normalization factor for DTW
            normalized_distance = distance / len(wp)
            
            if normalized_distance < min_distance:
                min_distance = normalized_distance
                best_measure = m
                
        return best_measure
