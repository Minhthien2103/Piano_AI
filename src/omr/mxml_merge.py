"""
Lossless pure-XML MusicXML merger for multi-page / multi-movement OMR outputs.
Avoids music21 parse -> append -> write('musicxml') round-trip KeyError crashes
on complex grand-staff scores with multiple voices (e.g. Audiveris voice '6').
"""

import copy
import os
import xml.etree.ElementTree as ET
import zipfile


def _load_musicxml_root(file_path: str) -> ET.Element:
    """Parse a .musicxml, .xml, or compressed .mxl file into its XML root Element."""
    if file_path.lower().endswith(".mxl"):
        with zipfile.ZipFile(file_path, "r") as zf:
            xml_names = [
                n for n in zf.namelist()
                if n.endswith(".xml") and not n.startswith("META-INF")
            ]
            if not xml_names:
                raise FileNotFoundError(f"No MusicXML root document found inside {file_path}")
            with zf.open(xml_names[0]) as src:
                return ET.fromstring(src.read())

    tree = ET.parse(file_path)
    return tree.getroot()


def merge_musicxml_files(file_paths: list[str], output_path: str) -> str:
    """
    Merge multiple partwise MusicXML files sequentially by part and renumber measures 1..N.
    Preserves per-page <attributes> (including <divisions>, <key>, <clef>) intact.
    """
    if not file_paths:
        raise ValueError("No MusicXML files provided to merge.")

    base_root = _load_musicxml_root(file_paths[0])
    base_parts = base_root.findall("part")
    if not base_parts:
        raise ValueError(f"No <part> elements found in {file_paths[0]}")

    for extra_path in file_paths[1:]:
        extra_root = _load_musicxml_root(extra_path)
        extra_parts = extra_root.findall("part")

        for part_idx, extra_part in enumerate(extra_parts):
            if part_idx >= len(base_parts):
                break
            target_part = base_parts[part_idx]
            extra_measures = extra_part.findall("measure")

            for m_pos, measure in enumerate(extra_measures):
                cloned = copy.deepcopy(measure)
                if m_pos == 0:
                    print_el = cloned.find("print")
                    if print_el is None:
                        print_el = ET.Element("print", {"new-page": "yes", "new-system": "yes"})
                        cloned.insert(0, print_el)
                    else:
                        print_el.set("new-page", "yes")
                target_part.append(cloned)

    # Renumber measures sequentially (1..N) across every part
    for part in base_parts:
        for idx, measure in enumerate(part.findall("measure"), start=1):
            measure.set("number", str(idx))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ET.ElementTree(base_root).write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path
