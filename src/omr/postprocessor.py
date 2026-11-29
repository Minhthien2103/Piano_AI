"""Post-processing repairs for OMR-generated MusicXML files.

All operations use pure standard-library XML manipulation so measure timings,
polyphonic voices, ties, and chords stay intact and runnable in lightweight
Python environments without requiring external binaries or `music21`.
"""

from __future__ import annotations

from collections import Counter
import os
import statistics
import xml.etree.ElementTree as ET

DIATONIC_STEPS = ("C", "D", "E", "F", "G", "A", "B")
STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
ACCIDENTAL_TO_ALTER = {
    "sharp": 1,
    "flat": -1,
    "natural": 0,
    "double-sharp": 2,
    "sharp-sharp": 2,
    "flat-flat": -2,
    "double-flat": -2,
}
ATTRIBUTES_ORDER = (
    "footnote",
    "level",
    "divisions",
    "key",
    "time",
    "staves",
    "part-symbol",
    "instruments",
    "clef",
    "staff-details",
    "transpose",
    "directive",
    "measure-style",
)


def _key_alter_for_step(step: str, fifths: int) -> int:
    if fifths > 0 and step in SHARP_ORDER[:fifths]:
        return 1
    if fifths < 0 and step in FLAT_ORDER[:-fifths]:
        return -1
    return 0


def _note_midi(note_el: ET.Element) -> int | None:
    pitch = note_el.find("pitch")
    if pitch is None:
        return None
    step = (pitch.findtext("step") or "").strip().upper()
    oct_text = pitch.findtext("octave")
    if step not in STEP_SEMITONES or oct_text is None:
        return None
    alter_text = pitch.findtext("alter")
    try:
        octave = int(oct_text)
        alter = int(round(float(alter_text))) if alter_text else 0
    except ValueError:
        return None
    return (octave + 1) * 12 + STEP_SEMITONES[step] + alter


def _set_pitch(pitch_el: ET.Element, step: str, octave: int, alter: int) -> None:
    for child in list(pitch_el):
        pitch_el.remove(child)
    step_el = ET.SubElement(pitch_el, "step")
    step_el.text = step
    if alter != 0:
        alter_el = ET.SubElement(pitch_el, "alter")
        alter_el.text = str(alter)
    oct_el = ET.SubElement(pitch_el, "octave")
    oct_el.text = str(octave)


def _insert_attributes_child(attrs_el: ET.Element, child: ET.Element) -> None:
    rank = {tag: idx for idx, tag in enumerate(ATTRIBUTES_ORDER)}
    target_rank = rank.get(child.tag, len(ATTRIBUTES_ORDER))
    insert_at = len(list(attrs_el))
    for idx, existing in enumerate(list(attrs_el)):
        if rank.get(existing.tag, len(ATTRIBUTES_ORDER)) > target_rank:
            insert_at = idx
            break
    attrs_el.insert(insert_at, child)


def _ensure_attributes(measure_el: ET.Element) -> ET.Element:
    attrs = measure_el.find("attributes")
    if attrs is not None:
        return attrs
    attrs = ET.Element("attributes")
    insert_at = 0
    for idx, child in enumerate(list(measure_el)):
        if child.tag in ("print",):
            insert_at = idx + 1
        else:
            break
    measure_el.insert(insert_at, attrs)
    return attrs


def _set_lh_bass_clef(measure_el: ET.Element, staff_number: str | None) -> None:
    """Inserts or updates `<clef [number='2']><sign>F</sign><line>4</line></clef>` cleanly."""
    attrs = _ensure_attributes(measure_el)
    for clef in attrs.findall("clef"):
        c_num = clef.attrib.get("number")
        if (staff_number is None and c_num in (None, "1")) or (c_num == staff_number):
            sign_el = clef.find("sign") or ET.SubElement(clef, "sign")
            sign_el.text = "F"
            line_el = clef.find("line") or ET.SubElement(clef, "line")
            line_el.text = "4"
            return

    clef = ET.Element("clef")
    if staff_number is not None:
        clef.attrib["number"] = staff_number
    sign_el = ET.SubElement(clef, "sign")
    sign_el.text = "F"
    line_el = ET.SubElement(clef, "line")
    line_el.text = "4"
    _insert_attributes_child(attrs, clef)


def synchronize_key_signatures(root: ET.Element) -> dict:
    """
    Repairs missing leading key signatures across multi-page OMR merges
    (e.g. Page 1 reads `fifths=0` while Pages 2..N agree on `fifths=3` with no `<cancel>`).
    Never overrides legitimate modulations after measure 1 or key changes with `<cancel>`.
    """
    parts = root.findall(".//part")
    if not parts:
        return {"updated": 0, "dominant_fifths": None}

    updated = 0
    chosen_fifths: int | None = None

    for part in parts:
        measures = part.findall("measure")
        if not measures:
            continue

        key_events: list[tuple[int, ET.Element, int, bool]] = []
        for m_idx, measure in enumerate(measures):
            for key_el in measure.findall("./attributes/key"):
                f_text = key_el.findtext("fifths")
                if f_text is None:
                    continue
                try:
                    fifths_val = int(f_text)
                except ValueError:
                    continue
                has_cancel = key_el.find("cancel") is not None
                key_events.append((m_idx, key_el, fifths_val, has_cancel))

        non_zero = [(idx, el, val, cancel) for idx, el, val, cancel in key_events if val != 0]
        if not non_zero:
            continue

        first_nonzero_idx, _, first_nonzero_val, first_has_cancel = non_zero[0]
        if first_has_cancel or first_nonzero_idx == 0:
            continue

        counts = Counter(val for _, _, val, _ in non_zero)
        dom_val, dom_count = counts.most_common(1)[0]
        if dom_val != first_nonzero_val or dom_count / len(non_zero) < 0.7:
            continue

        # Only repair if measure 1 had `fifths=0` (or had no `<key>` at all and next key appears after page break)
        m1_keys = [ev for ev in key_events if ev[0] == 0]
        if m1_keys and m1_keys[0][2] != 0:
            continue

        if m1_keys:
            for m_idx, key_el, val, cancel in key_events:
                if m_idx >= first_nonzero_idx:
                    break
                if val == 0 and not cancel:
                    f_el = key_el.find("fifths")
                    if f_el is not None:
                        f_el.text = str(dom_val)
                        updated += 1
                        chosen_fifths = dom_val
        elif first_nonzero_idx <= 16:
            attrs = _ensure_attributes(measures[0])
            key_el = ET.Element("key")
            f_el = ET.SubElement(key_el, "fifths")
            f_el.text = str(dom_val)
            _insert_attributes_child(attrs, key_el)
            updated += 1
            chosen_fifths = dom_val

    return {"updated": updated, "dominant_fifths": chosen_fifths}


def _neutralize_outlier_note(measure_el: ET.Element, note_el: ET.Element) -> None:
    """Removes or turns an outlier note into a timed rest without breaking chords or voice timing."""
    children = list(measure_el)
    try:
        idx = children.index(note_el)
    except ValueError:
        return

    is_chord_member = note_el.find("chord") is not None
    if is_chord_member:
        measure_el.remove(note_el)
        return

    next_note = None
    for nxt in children[idx + 1 :]:
        if nxt.tag == "note":
            next_note = nxt
            break
        if nxt.tag in ("backup", "forward"):
            break

    if next_note is not None and next_note.find("chord") is not None:
        chord_tag = next_note.find("chord")
        if chord_tag is not None:
            next_note.remove(chord_tag)
        measure_el.remove(note_el)
        return

    pitch_el = note_el.find("pitch")
    if pitch_el is not None:
        pitch_idx = list(note_el).index(pitch_el)
        note_el.remove(pitch_el)
        rest_el = ET.Element("rest")
        note_el.insert(pitch_idx, rest_el)

    for tag in ("accidental", "stem", "beam", "notations", "tie"):
        for child in note_el.findall(tag):
            note_el.remove(child)


def filter_extreme_pitch_outliers(root: ET.Element) -> dict:
    """
    Filters impossible/artifact OMR notes (e.g. tempo marks misread as C7 at Measure 1)
    while keeping valid high/low piano passages intact.
    """
    all_notes: list[tuple[int, ET.Element, ET.Element]] = []
    for part in root.findall(".//part"):
        for measure in part.findall("measure"):
            for note_el in measure.findall("note"):
                midi = _note_midi(note_el)
                if midi is not None:
                    all_notes.append((midi, measure, note_el))

    if not all_notes:
        return {"removed": 0, "notes": []}

    sorted_midis = sorted(m for m, _, _ in all_notes)
    n_tot = len(sorted_midis)
    tail = max(1, n_tot // 50) if n_tot >= 20 else 0
    low_anchor = sorted_midis[min(n_tot - 1, tail)]
    high_anchor = sorted_midis[max(0, n_tot - 1 - tail)]

    flagged: list[tuple[int, ET.Element, ET.Element]] = []
    for midi, measure, note_el in all_notes:
        out_of_piano = midi < 21 or midi > 108
        isolated_high = n_tot >= 20 and midi > 93 and (midi - high_anchor) >= 7
        isolated_low = n_tot >= 20 and midi < 24 and (low_anchor - midi) >= 7
        if out_of_piano or isolated_high or isolated_low:
            flagged.append((midi, measure, note_el))

    removed_info: list[str] = []
    for midi, measure, note_el in flagged:
        m_num = measure.attrib.get("number", "?")
        removed_info.append(f"M{m_num}:midi{midi}")
        _neutralize_outlier_note(measure, note_el)

    return {"removed": len(flagged), "details": removed_info}


def _remap_treble_note_to_bass(note_el: ET.Element, active_fifths: int) -> bool:
    """Remaps one `<note>` read in Treble clef (G2) down -12 diatonic steps to Bass clef (F4)."""
    pitch_el = note_el.find("pitch")
    if pitch_el is None:
        return False
    step = (pitch_el.findtext("step") or "").strip().upper()
    oct_text = pitch_el.findtext("octave")
    if step not in STEP_SEMITONES or oct_text is None:
        return False
    try:
        octave = int(oct_text)
    except ValueError:
        return False

    new_idx = octave * 7 + DIATONIC_STEPS.index(step) - 12
    new_oct, new_step_idx = divmod(new_idx, 7)
    new_step = DIATONIC_STEPS[new_step_idx]

    orig_alter_text = pitch_el.findtext("alter")
    orig_alter = int(round(float(orig_alter_text))) if orig_alter_text else 0
    orig_key_alter = _key_alter_for_step(step, active_fifths)
    acc_el = note_el.find("accidental")
    explicit_acc = acc_el is not None and (acc_el.text or "").strip().lower() in ACCIDENTAL_TO_ALTER

    if explicit_acc and orig_alter != orig_key_alter:
        new_alter = orig_alter
    else:
        new_alter = _key_alter_for_step(new_step, active_fifths)
        if acc_el is not None and new_alter == _key_alter_for_step(new_step, active_fifths):
            note_el.remove(acc_el)

    new_midi = (new_oct + 1) * 12 + STEP_SEMITONES[new_step] + new_alter
    if new_midi < 24:
        return False

    _set_pitch(pitch_el, new_step, new_oct, new_alter)
    return True


def _shift_note_octave(note_el: ET.Element, oct_delta: int) -> bool:
    pitch_el = note_el.find("pitch")
    if pitch_el is None:
        return False
    step = (pitch_el.findtext("step") or "").strip().upper()
    oct_text = pitch_el.findtext("octave")
    if step not in STEP_SEMITONES or oct_text is None:
        return False
    try:
        octave = int(oct_text) + oct_delta
    except ValueError:
        return False
    alter_text = pitch_el.findtext("alter")
    alter = int(round(float(alter_text))) if alter_text else 0
    new_midi = (octave + 1) * 12 + STEP_SEMITONES[step] + alter
    if new_midi < 24:
        return False
    _set_pitch(pitch_el, step, octave, alter)
    return True


def enforce_lh_octave_guard(root: ET.Element) -> dict:
    """
    Detects and fixes measures where the Left Hand (staff 2 / part 2) was misread in Treble clef
    or an octave too high while keeping genuine Bass-clef measures untouched.

    Strategy:
      1. Establish baseline `normal_lh_med` from non-inverted measures (`lh_med <= rh_med - 6` and `< 66`).
      2. Flag seed measures where `lh_med >= rh_med`, `lh_med >= 68`, and `lh_med - normal_lh_med >= 14`.
      3. Bridge 1–2 measure interior valleys (`gap >= 12`) and forward same-system extensions (`gap >= 17`)
         stopping whenever an explicit Bass clef reset appears.
      4. When active LH clef is `G` or region gap `>= 16.5`, apply diatonic `G2 -> F4` remap (-12 steps)
         and insert `<clef number='2'>F4</clef>` if active XML clef was `G`. Otherwise shift `-1` octave.
    """
    parts = root.findall(".//part")
    if not parts:
        return {"fixed_measures": [], "fixed_notes": 0, "mode": "none"}

    multi_part = len(parts) >= 2
    if multi_part:
        rh_measures = parts[0].findall("measure")
        lh_measures = parts[1].findall("measure")
        total_ms = min(len(rh_measures), len(lh_measures))
        clef_staff_attr = None
    else:
        rh_measures = parts[0].findall("measure")
        lh_measures = rh_measures
        total_ms = len(rh_measures)
        clef_staff_attr = "2"

    if total_ms == 0:
        return {"fixed_measures": [], "fixed_notes": 0, "mode": "none"}

    measure_records: list[dict] = []
    cur_fifths = 0
    cur_lh_clef = "F"

    for idx in range(total_ms):
        rh_m = rh_measures[idx]
        lh_m = lh_measures[idx]

        # Key signature usually sits on RH/master attributes block
        for key_el in rh_m.findall("./attributes/key"):
            f_text = key_el.findtext("fifths")
            if f_text is not None:
                try:
                    cur_fifths = int(f_text)
                except ValueError:
                    pass

        explicit_bass_reset = False
        explicit_lh_clef_change = False
        for clef_el in lh_m.findall("./attributes/clef"):
            c_num = clef_el.attrib.get("number")
            if multi_part or c_num == "2":
                sign = (clef_el.findtext("sign") or "").strip().upper()
                if sign in ("G", "F"):
                    cur_lh_clef = sign
                    explicit_lh_clef_change = True
                    if sign == "F":
                        explicit_bass_reset = True

        if multi_part:
            rh_notes = [n for n in rh_m.findall("note") if _note_midi(n) is not None]
            lh_notes = [n for n in lh_m.findall("note") if _note_midi(n) is not None]
        else:
            rh_notes = [
                n for n in rh_m.findall("note")
                if (n.findtext("staff") or "1") == "1" and _note_midi(n) is not None
            ]
            lh_notes = [
                n for n in lh_m.findall("note")
                if n.findtext("staff") == "2" and _note_midi(n) is not None
            ]

        rh_midis = [m for m in (_note_midi(n) for n in rh_notes) if m is not None]
        lh_midis = [m for m in (_note_midi(n) for n in lh_notes) if m is not None]

        measure_records.append(
            {
                "idx": idx,
                "number": rh_m.attrib.get("number") or str(idx + 1),
                "lh_measure_el": lh_m,
                "lh_notes": lh_notes,
                "rh_med": float(statistics.median(rh_midis)) if rh_midis else None,
                "lh_med": float(statistics.median(lh_midis)) if lh_midis else None,
                "lh_min": min(lh_midis) if lh_midis else None,
                "fifths": cur_fifths,
                "active_clef": cur_lh_clef,
                "explicit_bass_reset": explicit_bass_reset,
                "explicit_lh_clef_change": explicit_lh_clef_change,
            }
        )

    all_lh_pairs = [
        (r["lh_med"], r["rh_med"])
        for r in measure_records
        if r["lh_med"] is not None and r["rh_med"] is not None
    ]
    if not all_lh_pairs:
        return {"fixed_measures": [], "fixed_notes": 0, "mode": "none"}

    baseline = [lh for lh, rh in all_lh_pairs if lh <= rh - 6.0 and lh < 66.0]
    if len(baseline) >= 2:
        normal_lh_med = float(statistics.median(baseline))
    else:
        low_lh = [r["lh_med"] for r in measure_records if r["lh_med"] is not None and r["lh_med"] < 62.0]
        if low_lh:
            normal_lh_med = float(statistics.median(low_lh))
        else:
            rh_vals = [rh for _, rh in all_lh_pairs]
            normal_lh_med = min(float(statistics.median(rh_vals)) - 16.0, 54.0)

    # Protect pieces that legitimately open in explicit Treble clef (G) on Staff 2 with hand overlap
    # (e.g. Merry Christmas Mr. Lawrence M1..32 before Bass clef appears at M33).
    protected_opening_g_end = 0
    if measure_records[0]["explicit_lh_clef_change"] and measure_records[0]["active_clef"] == "G":
        first_f_idx = next(
            (i for i in range(1, total_ms) if measure_records[i]["explicit_lh_clef_change"] and measure_records[i]["active_clef"] == "F"),
            total_ms,
        )
        first_paired = next(
            (r for r in measure_records[:first_f_idx] if r["rh_med"] is not None and r["lh_med"] is not None),
            None,
        )
        if first_paired is not None and first_paired["lh_med"] >= first_paired["rh_med"] - 1.5:
            protected_opening_g_end = first_f_idx

    flagged = [False] * total_ms
    for i, r in enumerate(measure_records):
        if i < protected_opening_g_end:
            continue
        rh_med, lh_med = r["rh_med"], r["lh_med"]
        if rh_med is None or lh_med is None:
            continue
        if lh_med >= rh_med and lh_med >= 68.0 and (lh_med - normal_lh_med) >= 14.0:
            flagged[i] = True

    if not any(flagged):
        return {"fixed_measures": [], "fixed_notes": 0, "mode": "none"}

    # Bridge 1–2 measure interior valleys between flagged anchors inside same clef block
    bridged = list(flagged)
    flagged_indices = [i for i, flag in enumerate(flagged) if flag]
    for a, b in zip(flagged_indices, flagged_indices[1:]):
        if 1 < (b - a) <= 3:
            can_bridge = True
            for k in range(a + 1, b):
                rec = measure_records[k]
                if rec["explicit_bass_reset"] or rec["lh_med"] is None:
                    can_bridge = False
                    break
                if (rec["lh_med"] - normal_lh_med) < 12.0:
                    can_bridge = False
                    break
            if can_bridge:
                for k in range(a + 1, b):
                    bridged[k] = True

    # Extend forward across immediately trailing high-Treble measures (e.g. River M9 after M6-8)
    for i in range(1, total_ms):
        if bridged[i - 1] and not bridged[i]:
            rec = measure_records[i]
            if (
                not rec["explicit_bass_reset"]
                and rec["lh_med"] is not None
                and rec["lh_med"] >= 70.0
                and (rec["lh_med"] - normal_lh_med) >= 17.0
            ):
                bridged[i] = True

    # Group contiguous spans (splitting on explicit clef tag boundaries)
    regions: list[list[dict]] = []
    cur_region: list[dict] = []
    for i, rec in enumerate(measure_records):
        if not bridged[i]:
            if cur_region:
                regions.append(cur_region)
                cur_region = []
            continue
        if cur_region and rec["explicit_lh_clef_change"]:
            regions.append(cur_region)
            cur_region = [rec]
        else:
            cur_region.append(rec)
    if cur_region:
        regions.append(cur_region)

    fixed_measures: list[str] = []
    fixed_notes = 0
    used_modes: set[str] = set()

    for region in regions:
        first_rec = region[0]
        lh_meds = [r["lh_med"] for r in region if r["lh_med"] is not None]
        region_med = float(statistics.median(lh_meds))
        gap = region_med - normal_lh_med
        use_clef_remap = first_rec["active_clef"] == "G" or gap >= 16.5

        if use_clef_remap:
            if first_rec["active_clef"] == "G":
                _set_lh_bass_clef(first_rec["lh_measure_el"], clef_staff_attr)
                for r in region:
                    r["active_clef"] = "F"
            for r in region:
                m_fixed = 0
                for n_el in r["lh_notes"]:
                    if _remap_treble_note_to_bass(n_el, r["fifths"]):
                        m_fixed += 1
                if m_fixed:
                    fixed_notes += m_fixed
                    fixed_measures.append(str(r["number"]))
            used_modes.add("clef_remap")
        else:
            for r in region:
                m_fixed = 0
                for n_el in r["lh_notes"]:
                    if _shift_note_octave(n_el, -1):
                        m_fixed += 1
                if m_fixed:
                    fixed_notes += m_fixed
                    fixed_measures.append(str(r["number"]))
            used_modes.add("octave_down_12")

    return {
        "fixed_measures": fixed_measures,
        "fixed_notes": fixed_notes,
        "mode": "+".join(sorted(used_modes)) if used_modes else "none",
    }


def fix_roll_notes_lh_octave(notes: list[dict]) -> list[dict]:
    """
    Fallback measure-level Left-Hand octave guard on flattened `roll_data['notes']` dicts.
    Used only when `parse_to_roll(..., fix_omr_lh_octave=True)` is called directly on raw XML
    that bypassed `postprocess_musicxml`. Leaves non-inverted Bass clef measures untouched.
    """
    if not notes:
        return notes

    by_measure: dict[int, dict[int, list[dict]]] = {}
    for n in notes:
        m = int(n.get("measure", 1))
        p = int(n.get("part_index", 0))
        by_measure.setdefault(m, {}).setdefault(p, []).append(n)

    rh_lh_pairs: list[tuple[int, float, float]] = []
    for m, parts_dict in sorted(by_measure.items()):
        if 0 in parts_dict and 1 in parts_dict:
            rh_med = float(statistics.median(int(x["midi"]) for x in parts_dict[0]))
            lh_med = float(statistics.median(int(x["midi"]) for x in parts_dict[1]))
            rh_lh_pairs.append((m, rh_med, lh_med))

    if not rh_lh_pairs:
        return notes

    baseline = [lh for _, rh, lh in rh_lh_pairs if lh <= rh - 6.0 and lh < 66.0]
    if baseline:
        normal_lh_med = float(statistics.median(baseline))
    else:
        normal_lh_med = min(float(statistics.median(rh for _, rh, _ in rh_lh_pairs)) - 16.0, 54.0)

    step_names = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
    for m, rh_med, lh_med in rh_lh_pairs:
        if lh_med >= rh_med and lh_med >= 68.0 and (lh_med - normal_lh_med) >= 14.0:
            gap = lh_med - normal_lh_med
            shift = -24 if gap >= 18.0 else -12
            lh_list = by_measure[m][1]
            if min(int(x["midi"]) for x in lh_list) + shift < 24:
                shift = -12
            if min(int(x["midi"]) for x in lh_list) + shift < 24:
                continue
            for item in lh_list:
                new_midi = int(item["midi"]) + shift
                item["midi"] = new_midi
                item["note"] = f"{step_names[new_midi % 12]}{(new_midi // 12) - 1}"
    return notes


def _format_measure_ranges(measure_nums: list[str]) -> str:
    if not measure_nums:
        return ""
    ints: list[int] = []
    for s in measure_nums:
        try:
            ints.append(int(s))
        except ValueError:
            return ", ".join(measure_nums)
    ints = sorted(set(ints))
    ranges: list[str] = []
    start = end = ints[0]
    for v in ints[1:]:
        if v == end + 1:
            end = v
        else:
            ranges.append(f"{start}" if start == end else f"{start}–{end}")
            start = end = v
    ranges.append(f"{start}" if start == end else f"{start}–{end}")
    return ", ".join(ranges)


def postprocess_musicxml(
    input_path: str,
    output_path: str | None = None,
    fix_lh_guard: bool = True,
    sync_keys: bool = True,
    filter_outliers: bool = True,
    only_write_if_modified: bool = False,
) -> dict:
    """
    Applies safe MusicXML post-processing fixes and writes the result to `output_path`
    (defaults to overwriting `input_path` in-place). Returns structured repair stats
    plus human-readable Vietnamese warning messages for UI surfacing.
    """
    dest_path = output_path or input_path
    tree = ET.parse(input_path)
    root = tree.getroot()

    key_report = synchronize_key_signatures(root) if sync_keys else {"updated": 0, "dominant_fifths": None}
    outlier_report = filter_extreme_pitch_outliers(root) if filter_outliers else {"removed": 0, "details": []}
    lh_report = enforce_lh_octave_guard(root) if fix_lh_guard else {"fixed_measures": [], "fixed_notes": 0, "mode": "none"}

    modified = bool(key_report["updated"] or outlier_report["removed"] or lh_report["fixed_notes"])
    should_write = modified or (
        not only_write_if_modified and os.path.abspath(dest_path) != os.path.abspath(input_path)
    )
    actual_out = dest_path if should_write else input_path
    if should_write:
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        ET.indent(tree, space="  ")
        tree.write(dest_path, encoding="utf-8", xml_declaration=True)

    messages: list[str] = []
    if lh_report["fixed_measures"]:
        span = _format_measure_ranges(lh_report["fixed_measures"])
        messages.append(
            f"Đã tự động sửa lỗi OMR đọc nhầm khóa/quãng ở tay trái tại ô nhịp {span} "
            f"(hiệu chỉnh {lh_report['fixed_notes']} nốt, giữ nguyên các ô nhịp khóa Fa đúng)."
        )
    if key_report["updated"] and key_report["dominant_fifths"] is not None:
        fifths = key_report["dominant_fifths"]
        label = f"{fifths} dấu thăng" if fifths > 0 else f"{-fifths} dấu giáng"
        messages.append(f"Đã đồng bộ hóa biểu trang đầu sang {label} khớp với các trang sau.")
    if outlier_report["removed"]:
        messages.append(
            f"Đã lọc {outlier_report['removed']} nốt nhiễu cực trị do ký hiệu tempo/văn bản."
        )

    return {
        "output_path": actual_out,
        "modified": modified,
        "key_sync": key_report,
        "outliers": outlier_report,
        "lh_guard": lh_report,
        "messages": messages,
    }
