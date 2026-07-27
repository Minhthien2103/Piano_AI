"""
Piano Roll component renderer.
Injects score data into the piano_roll.html template and returns the HTML
for embedding in Streamlit via st.components.v1.html().
"""

import os
import json


TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), 'piano_roll.html')


def render_piano_roll(roll_data: dict, height: int = 600, key_height: int = 120) -> str:
    """
    Renders the piano roll HTML with the provided roll data injected.

    Args:
        roll_data: Output of MusicXMLParser.parse_to_roll()
        height:     Total component height in pixels
        key_height: Height of the keyboard at the bottom in pixels

    Returns:
        A complete HTML string ready for st.components.v1.html()
    """
    with open(TEMPLATE_PATH, 'r', encoding='utf-8') as f:
        html = f.read()

    notes_json = json.dumps(roll_data['notes'])
    bpm        = roll_data.get('tempo_bpm', 120)
    time_sig   = roll_data.get('time_signature', '4/4')
    total_beats = roll_data.get('total_beats', 32.0)
    note_count = len(roll_data['notes'])

    html = html.replace('__HEIGHT__',       str(height))
    html = html.replace('__KEY_HEIGHT__',   str(key_height))
    html = html.replace('__NOTES_JSON__',   notes_json)
    html = html.replace('__BPM__',          str(bpm))
    html = html.replace('__TIME_SIG__',     time_sig)
    html = html.replace('__TOTAL_BEATS__',  str(total_beats))
    html = html.replace('__NOTE_COUNT__',   str(note_count))

    return html
