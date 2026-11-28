import os
import sys

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.parser.mxml_parser import MusicXMLParser

def evaluate_omr(ground_truth_path, test_path, model_name):
    print(f"\n--- Evaluating {model_name} ---")
    if not os.path.exists(test_path):
        print(f"Error: Could not find {test_path}. Have you run the runner script for this model yet?")
        return

    parser = MusicXMLParser()
    try:
        gt_data = parser.parse_to_roll(ground_truth_path)
        test_data = parser.parse_to_roll(test_path, fix_omr_lh_octave=False)
    except Exception as e:
        print(f"Error parsing XML files: {e}")
        return

    # Extract notes as tuples of (measure, note_name)
    # Using 'measure' and 'note' string (e.g. 'C#4') to account for sharps and pitch accurately
    # Ignore start_beat and duration since OMR often misinterprets exact rhythmic placement slightly.
    gt_notes = set()
    for n in gt_data["notes"]:
        gt_notes.add((n["measure"], n["note"]))
        
    test_notes = set()
    for n in test_data["notes"]:
        test_notes.add((n["measure"], n["note"]))

    correct = gt_notes.intersection(test_notes)
    missing = gt_notes - test_notes
    extra = test_notes - gt_notes

    true_positives = len(correct)
    false_positives = len(extra)
    false_negatives = len(missing)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"Correct Notes (True Positives):  {true_positives}")
    print(f"Missing Notes (False Negatives): {false_negatives}")
    print(f"Extra Notes   (False Positives): {false_positives}")
    print(f"")
    print(f"Precision: {precision:.2f}")
    print(f"Recall:    {recall:.2f}")
    print(f"F1 Score:  {f1_score:.2f}")

if __name__ == "__main__":
    GT_FILE = "data/piano_sheet/raw_musicxml/River-flows-in-you.musicxml"
    AUDIVERIS_FILE = "data/piano_sheet/raw_musicxml/River-flows-in-you_audiveris.musicxml"
    CLARITY_FILE = "data/piano_sheet/raw_musicxml/River-flows-in-you_clarity.musicxml"
    
    if not os.path.exists(GT_FILE):
        print(f"Ground truth file missing: {GT_FILE}")
    else:
        evaluate_omr(GT_FILE, AUDIVERIS_FILE, "Audiveris")
        evaluate_omr(GT_FILE, CLARITY_FILE, "Clarity-OMR")
