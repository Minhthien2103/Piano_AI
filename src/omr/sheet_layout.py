"""
Sheet-music visual layout & measure coordinate mapper.

Combines MusicXML structural breaks (<print new-page="yes"/>, <print new-system="yes"/>,
optional <measure width="...">, and beat spans) with fast morphological staff-system and
barline detection on uploaded sheet images so the UI can drive a smooth, beat-synced
playhead bar across the user's original uploaded sheet pages.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image

from src.omr.mxml_merge import _load_musicxml_root


def _parse_beats_per_measure(time_sig: str) -> float:
    try:
        num_s, den_s = (time_sig or "4/4").split("/")
        num = int(num_s)
        den = int(den_s)
        if num > 0 and den > 0:
            return num * (4.0 / den)
    except Exception:
        pass
    return 4.0


def extract_musicxml_measure_structure(
    musicxml_path: str,
    roll_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Extract chronological per-measure metadata from MusicXML + roll_data:
      [{ measure, page_idx, system_in_page, global_system, start_beat, end_beat, xml_width, note_count }]
    """
    notes = (roll_data or {}).get("notes", [])
    default_bpm_beats = _parse_beats_per_measure(str((roll_data or {}).get("time_signature", "4/4")))

    notes_by_measure: dict[int, list[dict[str, Any]]] = {}
    for n in notes:
        m_num = int(n.get("measure", 1))
        notes_by_measure.setdefault(m_num, []).append(n)

    xml_measures: list[dict[str, Any]] = []
    if musicxml_path and os.path.isfile(musicxml_path):
        try:
            root = _load_musicxml_root(musicxml_path)
            parts = root.findall(".//part")
            if parts:
                ref_part = parts[0]
                page_idx = 0
                sys_in_page = 0
                global_sys = 0
                divisions = 1
                beats_per_m = default_bpm_beats
                running_beat = 0.0

                for idx, m_el in enumerate(ref_part.findall("measure"), start=1):
                    raw_num = (m_el.attrib.get("number") or "").strip()
                    m_num = int(raw_num) if raw_num.isdigit() else idx

                    pr = m_el.find("print")
                    if idx > 1 and pr is not None:
                        if pr.attrib.get("new-page") == "yes":
                            page_idx += 1
                            sys_in_page = 0
                            global_sys += 1
                        elif pr.attrib.get("new-system") == "yes":
                            sys_in_page += 1
                            global_sys += 1

                    for attr_el in m_el.findall("attributes"):
                        div_txt = attr_el.findtext("divisions")
                        if div_txt:
                            try:
                                divisions = max(1, int(float(div_txt)))
                            except ValueError:
                                pass
                        b_txt = attr_el.findtext("time/beats")
                        bt_txt = attr_el.findtext("time/beat-type")
                        if b_txt and bt_txt:
                            try:
                                bn, bd = int(b_txt), int(bt_txt)
                                if bn > 0 and bd > 0:
                                    beats_per_m = bn * (4.0 / bd)
                            except ValueError:
                                pass

                    # Measure duration from XML forward cursor or fallback to time signature
                    cursor = 0.0
                    max_cursor = 0.0
                    last_start = 0.0
                    for child in m_el:
                        if child.tag == "backup":
                            dt = child.findtext("duration")
                            if dt:
                                cursor -= float(dt) / divisions
                        elif child.tag == "forward":
                            dt = child.findtext("duration")
                            if dt:
                                cursor += float(dt) / divisions
                                max_cursor = max(max_cursor, cursor)
                        elif child.tag == "note":
                            dt = child.findtext("duration")
                            if not dt:
                                continue
                            dur_b = float(dt) / divisions
                            if child.find("chord") is None:
                                last_start = cursor
                                cursor += dur_b
                                max_cursor = max(max_cursor, cursor)
                            else:
                                max_cursor = max(max_cursor, last_start + dur_b)

                    m_dur = max_cursor if max_cursor > 0.05 else beats_per_m
                    m_notes = notes_by_measure.get(m_num, [])
                    if m_notes:
                        sb = min(float(x["start_beat"]) for x in m_notes)
                        eb = max(float(x["start_beat"]) + float(x.get("duration_beats", 0.25)) for x in m_notes)
                        # Snap start_beat to barline when measure begins with a rest
                        start_b = min(running_beat, sb) if abs(running_beat - sb) <= beats_per_m else sb
                        end_b = max(eb, start_b + m_dur)
                    else:
                        start_b = running_beat
                        end_b = running_beat + m_dur

                    running_beat = end_b

                    w_attr = m_el.attrib.get("width")
                    xml_w: float | None = None
                    if w_attr:
                        try:
                            val = float(w_attr)
                            if val > 1.0:
                                xml_w = val
                        except ValueError:
                            pass

                    xml_measures.append(
                        {
                            "measure": m_num,
                            "page_idx": page_idx,
                            "system_in_page": sys_in_page,
                            "global_system": global_sys,
                            "start_beat": round(start_b, 4),
                            "end_beat": round(end_b, 4),
                            "xml_width": xml_w,
                            "note_count": len(m_notes),
                        }
                    )
        except Exception:
            xml_measures = []

    if xml_measures:
        # Ensure strictly monotonic non-overlapping [start_beat, end_beat] across measures
        for i in range(len(xml_measures) - 1):
            nxt_s = xml_measures[i + 1]["start_beat"]
            if nxt_s > xml_measures[i]["start_beat"] + 0.05:
                xml_measures[i]["end_beat"] = round(nxt_s, 4)
        return xml_measures

    # Fallback purely from roll_data if MusicXML is unavailable
    max_m = max(notes_by_measure.keys(), default=1)
    fallback: list[dict[str, Any]] = []
    cur_b = 0.0
    for idx, m_num in enumerate(range(1, max_m + 1)):
        m_notes = notes_by_measure.get(m_num, [])
        if m_notes:
            sb = min(float(x["start_beat"]) for x in m_notes)
            eb = max(float(x["start_beat"]) + float(x.get("duration_beats", 0.25)) for x in m_notes)
            start_b = min(cur_b, sb) if idx > 0 else min(0.0, sb)
            end_b = max(eb, start_b + default_bpm_beats * 0.5)
        else:
            start_b = cur_b
            end_b = cur_b + default_bpm_beats
        cur_b = end_b
        sys_idx = idx // 4
        fallback.append(
            {
                "measure": m_num,
                "page_idx": 0,
                "system_in_page": sys_idx,
                "global_system": sys_idx,
                "start_beat": round(start_b, 4),
                "end_beat": round(end_b, 4),
                "xml_width": None,
                "note_count": len(m_notes),
            }
        )
    return fallback


def _detect_page_systems(
    gray: np.ndarray,
    expected_systems: int,
) -> list[tuple[float, float, float, float]]:
    """
    Detect normalized (x0, y0, x1, y1) bounding boxes for `expected_systems` grand-staff
    systems on a grayscale page image (shape H x W, uint8).
    """
    h, w = gray.shape
    if expected_systems <= 0 or h < 64 or w < 64:
        return []

    # Downsample to ~900px height for fast, resolution-independent morphology
    scale = max(1.0, h / 900.0)
    sh = max(64, int(round(h / scale)))
    sw = max(64, int(round(w / scale)))
    if sh != h or sw != w:
        pil_small = Image.fromarray(gray).resize((sw, sh), Image.Resampling.BILINEAR)
        arr = np.asarray(pil_small, dtype=np.float32)
    else:
        arr = gray.astype(np.float32)

    # Highlight thin horizontal dark lines (staff lines) relative to vertical neighborhood
    k_vert = max(7, (sh // 90) | 1)
    pad = k_vert // 2
    padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=0)
    csum = np.vstack([np.zeros((1, sw), dtype=np.float32), csum])
    local_bg = (csum[k_vert : k_vert + sh] - csum[:sh]) / float(k_vert)
    horiz_line_mask = (local_bg - arr) > 16.0

    # Require continuous horizontal line segments so bold text titles (whose short strokes
    # sum vertically/horizontally) never masquerade as 5-line musical staves.
    line_v = horiz_line_mask.copy()
    line_v[1:, :] |= horiz_line_mask[:-1, :]
    line_v[:-1, :] |= horiz_line_mask[1:, :]
    kw = max(12, int(round(sw * 0.032)))
    hpad = kw // 2
    hp = np.pad(line_v.astype(np.int32), ((0, 0), (hpad, kw - 1 - hpad)), mode="constant")
    hcs = np.hstack([np.zeros((sh, 1), dtype=np.int32), np.cumsum(hp, axis=1)])
    cont_line_mask = (hcs[:, kw : kw + sw] - hcs[:, :sw]) >= int(kw * 0.85)

    # Trim extreme left/right 4% page borders to ignore scanner edges
    mx = max(2, int(sw * 0.04))
    row_line_density = cont_line_mask[:, mx : sw - mx].mean(axis=1)

    # Rows belonging to a 5-line staff have strong continuous horizontal line coverage (>22% of width)
    active_rows = row_line_density > 0.22
    if active_rows.sum() < expected_systems * 10:
        active_rows = row_line_density > 0.14

    # Group nearby staff-line rows into individual 5-line staves (bridging inter-line space ~1.5% H)
    staff_gap = max(3, int(round(sh * 0.015)))
    min_staff_h = max(7, int(round(sh * 0.013)))
    min_active_rows = max(5, int(round(sh * 0.008)))
    raw_clusters: list[tuple[int, int]] = []
    in_s = False
    s0 = 0
    last_y = 0
    for y in range(sh):
        if active_rows[y]:
            if not in_s:
                in_s = True
                s0 = y
            last_y = y
        elif in_s and (y - last_y) > staff_gap:
            raw_clusters.append((s0, last_y))
            in_s = False
    if in_s:
        raw_clusters.append((s0, last_y))

    # Reject narrow header rules, top watermarks, 8va brackets, and isolated single horizontal lines
    staves: list[tuple[int, int]] = []
    for c0, c1 in raw_clusters:
        ch = c1 - c0 + 1
        act = int(active_rows[c0 : c1 + 1].sum())
        max_d = float(row_line_density[c0 : c1 + 1].max())
        col_hits = cont_line_mask[c0 : c1 + 1, :].sum(axis=0)
        xs = np.where(col_hits >= 2)[0]
        span_ratio = ((int(xs[-1]) - int(xs[0])) / float(sw)) if len(xs) >= 2 else 0.0
        if ch >= min_staff_h and act >= min_active_rows and max_d >= 0.24 and span_ratio >= 0.28:
            staves.append((c0, c1))

    # Group staves into `expected_systems` grand-staff systems
    systems_y: list[tuple[int, int]] = []
    if len(staves) == 2 * expected_systems:
        for k in range(expected_systems):
            systems_y.append((staves[2 * k][0], staves[2 * k + 1][1]))
    elif len(staves) >= expected_systems and len(staves) > 0:
        # Iteratively merge the closest adjacent pair of clusters until len == expected_systems
        clusters = list(staves)
        while len(clusters) > expected_systems:
            best_i = 0
            best_gap = 10**9
            for i in range(len(clusters) - 1):
                # Prefer merging pairs that don't create an absurdly tall cluster
                gap = clusters[i + 1][0] - clusters[i][1]
                merged_span = clusters[i + 1][1] - clusters[i][0]
                penalty = gap + (merged_span * 0.55)
                if penalty < best_gap:
                    best_gap = penalty
                    best_i = i
            clusters[best_i] = (clusters[best_i][0], clusters[best_i + 1][1])
            clusters.pop(best_i + 1)
        systems_y = clusters
    else:
        # Clean uniform fallback inside overall ink bounds
        ink_rows = np.where((arr[:, mx : sw - mx] < 195).mean(axis=1) > 0.02)[0]
        top_y = int(ink_rows[0]) if len(ink_rows) else int(sh * 0.08)
        bot_y = int(ink_rows[-1]) if len(ink_rows) else int(sh * 0.92)
        span = max(bot_y - top_y, expected_systems * 20)
        step = span / float(expected_systems)
        for k in range(expected_systems):
            y_a = int(round(top_y + k * step + step * 0.08))
            y_b = int(round(top_y + (k + 1) * step - step * 0.08))
            systems_y.append((max(0, y_a), min(sh - 1, max(y_a + 6, y_b))))

    # Measure horizontal [x0, x1] per system from continuous staff-line extent + vertical padding
    results: list[tuple[float, float, float, float]] = []
    for sy0, sy1 in systems_y:
        band_h = max(sy1 - sy0, 8)
        sub_lines = cont_line_mask[sy0 : sy1 + 1, :]
        col_hits = sub_lines.sum(axis=0)
        xs = np.where(col_hits >= max(2, band_h // 18))[0]
        if len(xs) < 10:
            xs = np.where(horiz_line_mask[sy0 : sy1 + 1, :].sum(axis=0) >= max(2, band_h // 18))[0]
        if len(xs) < 10:
            dark_cols = (arr[sy0 : sy1 + 1, :] < 185).sum(axis=0)
            xs = np.where(dark_cols >= 2)[0]

        if len(xs) >= 2:
            # Trim 0.5% outliers for stray smudges
            lx = int(np.percentile(xs, 0.5))
            rx = int(np.percentile(xs, 99.5))
        else:
            lx = int(sw * 0.06)
            rx = int(sw * 0.94)

        if rx - lx < sw * 0.18:
            lx = min(lx, int(sw * 0.07))
            rx = max(rx, int(sw * 0.93))

        # Add comfortable vertical padding for ledger lines around the grand staff
        pad_y = max(4, int(round(band_h * 0.16)))
        ny0 = max(0.0, (sy0 - pad_y) / float(sh))
        ny1 = min(1.0, (sy1 + pad_y) / float(sh))
        nx0 = max(0.0, min(0.95, lx / float(sw)))
        nx1 = min(1.0, max(nx0 + 0.05, rx / float(sw)))
        results.append((round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)))

    return results


def _allocate_measure_x_spans(
    sys_x0: float,
    sys_x1: float,
    sys_measures: list[dict[str, Any]],
) -> list[tuple[float, float]]:
    """
    Partition a system's horizontal span [sys_x0, sys_x1] across its measures.
    Uses Audiveris <measure width="..."> when present; otherwise weights measures by
    musical content + opening clef/key-signature inset on the first measure of the system.
    """
    n_m = len(sys_measures)
    if n_m <= 0:
        return []
    total_w = max(sys_x1 - sys_x0, 0.05)

    # Opening clef + key/time signature takes ~6.5% of a system's width before beat 1 of measure 0
    clef_inset = min(total_w * 0.068, 0.058)
    usable_x0 = sys_x0 + clef_inset
    usable_w = max(sys_x1 - usable_x0, 0.03)

    xml_widths = [m.get("xml_width") for m in sys_measures]
    if all(w is not None and w > 0 for w in xml_widths):
        weights = [float(w) for w in xml_widths]  # type: ignore[arg-type]
        # Note: Audiveris width on the 1st measure of a system includes clef/key area;
        # subtract a modest fraction from weight[0] since we already inset usable_x0.
        if len(weights) > 1:
            avg_rest = sum(weights[1:]) / (len(weights) - 1)
            weights[0] = max(avg_rest * 0.55, weights[0] - avg_rest * 0.28)
    else:
        weights = []
        for m in sys_measures:
            beats = max(0.5, float(m["end_beat"]) - float(m["start_beat"]))
            n_cnt = int(m.get("note_count", 0))
            # Blend beat duration with note count (denser measures print slightly wider)
            weights.append(0.55 * beats + 0.45 * max(1.5, min(n_cnt * 0.45, 8.0)))

    w_sum = sum(weights) or float(n_m)
    spans: list[tuple[float, float]] = []
    cur_x = usable_x0
    for idx, wt in enumerate(weights):
        seg_w = usable_w * (wt / w_sum)
        nx1 = sys_x1 if idx == n_m - 1 else (cur_x + seg_w)
        spans.append((round(cur_x, 4), round(nx1, 4)))
        cur_x = nx1
    return spans


def build_sheet_layout(
    musicxml_path: str,
    roll_data: dict[str, Any] | None,
    page_image_paths: list[str] | None = None,
) -> dict[str, Any]:
    """
    Build the complete sheet layout dictionary for frontend synchronization:
      {
        "has_images": bool,
        "page_count": int,
        "pages": [{ "page_index": int, "width": int, "height": int }],
        "measures": [{
          "measure": int, "page_index": int, "system_index": int,
          "start_beat": float, "end_beat": float,
          "x0": float, "x1": float, "y0": float, "y1": float
        }]
      }
    """
    struct = extract_musicxml_measure_structure(musicxml_path, roll_data=roll_data)
    valid_pages = [p for p in (page_image_paths or []) if p and os.path.isfile(p)]
    page_count = len(valid_pages)

    if page_count == 0:
        return {
            "has_images": False,
            "page_count": 0,
            "pages": [],
            "measures": [
                {
                    "measure": m["measure"],
                    "page_index": int(m["page_idx"]),
                    "system_index": int(m["global_system"]),
                    "start_beat": m["start_beat"],
                    "end_beat": m["end_beat"],
                    "x0": 0.0,
                    "x1": 1.0,
                    "y0": 0.0,
                    "y1": 1.0,
                }
                for m in struct
            ],
        }

    # Clamp or redistribute page_idx if XML had fewer/more page tags than uploaded images
    max_xml_page = max((int(m["page_idx"]) for m in struct), default=0)
    if page_count == 1:
        for m in struct:
            m["page_idx"] = 0
    elif max_xml_page == 0 and page_count > 1 and struct:
        # Distribute global systems proportionally across uploaded pages
        total_sys = max((int(m["global_system"]) for m in struct), default=0) + 1
        for m in struct:
            gs = int(m["global_system"])
            p_assigned = min(page_count - 1, int((gs * page_count) // max(total_sys, 1)))
            m["page_idx"] = p_assigned
    else:
        for m in struct:
            m["page_idx"] = min(max(0, int(m["page_idx"])), page_count - 1)

    # Re-index local system_in_page cleanly per page
    by_page_systems: dict[int, list[list[dict[str, Any]]]] = {p: [] for p in range(page_count)}
    for p_idx in range(page_count):
        p_measures = [m for m in struct if int(m["page_idx"]) == p_idx]
        cur_gs: int | None = None
        for m in p_measures:
            if cur_gs is None or int(m["global_system"]) != cur_gs:
                by_page_systems[p_idx].append([])
                cur_gs = int(m["global_system"])
            by_page_systems[p_idx][-1].append(m)

    pages_meta: list[dict[str, Any]] = []
    out_measures: list[dict[str, Any]] = []
    global_sys_counter = 0

    for p_idx, img_path in enumerate(valid_pages):
        with Image.open(img_path) as im:
            im_gray = im.convert("L")
            pw, ph = im_gray.size
            gray_np = np.asarray(im_gray, dtype=np.uint8)

        pages_meta.append({"page_index": p_idx, "width": pw, "height": ph})
        sys_groups = by_page_systems.get(p_idx, [])
        if not sys_groups:
            continue

        sys_boxes = _detect_page_systems(gray_np, expected_systems=len(sys_groups))
        for s_local_idx, sys_m_list in enumerate(sys_groups):
            sx0, sy0, sx1, sy1 = sys_boxes[s_local_idx]
            x_spans = _allocate_measure_x_spans(sx0, sx1, sys_m_list)
            for m_item, (mx0, mx1) in zip(sys_m_list, x_spans):
                out_measures.append(
                    {
                        "measure": int(m_item["measure"]),
                        "page_index": p_idx,
                        "system_index": global_sys_counter,
                        "start_beat": m_item["start_beat"],
                        "end_beat": m_item["end_beat"],
                        "x0": mx0,
                        "x1": mx1,
                        "y0": sy0,
                        "y1": sy1,
                    }
                )
            global_sys_counter += 1

    out_measures.sort(key=lambda x: (x["start_beat"], x["measure"]))
    return {
        "has_images": True,
        "page_count": page_count,
        "pages": pages_meta,
        "measures": out_measures,
    }
