from typing import Any

import numpy as np

_PITCH_CLASSES_ASCII = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _midi_to_ascii(midi_num: int) -> str:
    octave = (int(midi_num) // 12) - 1
    return f"{_PITCH_CLASSES_ASCII[int(midi_num) % 12]}{octave}"


def filter_score_notes_by_hand(notes: list[dict[str, Any]], hand: str = "both") -> list[dict[str, Any]]:
    """Filter score roll notes by hand ('both', 'cover', 'rh', or 'lh')."""
    mode = (hand or "both").strip().lower()
    if mode == "rh":
        return [n for n in notes if int(n.get("part_index", 0)) == 0]
    if mode == "lh":
        return [n for n in notes if int(n.get("part_index", 0)) != 0]
    return list(notes)


def filter_detected_notes_for_hand(
    detected_notes: list[dict[str, Any]],
    all_score_notes: list[dict[str, Any]],
    hand: str = "both",
) -> list[dict[str, Any]]:
    """
    When grading single-hand practice ('rh' or 'lh') on a recording where the user played
    both hands together, strip out clear opposite-hand accompaniment/melody register notes
    so they are not falsely penalized as 'extra' errors.
    """
    mode = (hand or "both").strip().lower()
    if mode not in ("rh", "lh") or not detected_notes or not all_score_notes:
        return list(detected_notes)

    rh_midis = [int(n["midi"]) for n in all_score_notes if int(n.get("part_index", 0)) == 0]
    lh_midis = [int(n["midi"]) for n in all_score_notes if int(n.get("part_index", 0)) != 0]
    if not rh_midis or not lh_midis:
        return list(detected_notes)

    if mode == "rh":
        # Ignore bass notes strictly below RH range (leaving a 2-semitone margin around lowest RH note)
        rh_floor = min(rh_midis) - 2
        lh_upper = int(np.percentile(lh_midis, 85))
        cutoff = min(rh_floor, lh_upper + 1)
        filtered = [d for d in detected_notes if int(d["midi"]) >= cutoff]
        return filtered if filtered else list(detected_notes)

    # mode == "lh": ignore treble melody notes strictly above LH range
    lh_ceil = max(lh_midis) + 2
    rh_lower = int(np.percentile(rh_midis, 15))
    cutoff = max(lh_ceil, rh_lower - 1)
    filtered = [d for d in detected_notes if int(d["midi"]) <= cutoff]
    return filtered if filtered else list(detected_notes)


def group_audio_notes_into_clusters(
    detected_notes: list[dict[str, Any]],
    onset_tol_sec: float = 0.055,
) -> list[dict[str, Any]]:
    """
    Group nearly simultaneous audio note onsets into polyphonic clusters anchored to the
    first note of each cluster (preventing infinite chaining across fast runs).
    Distinct pitches inside a 55ms fast run/roll stay intact inside the cluster.
    """
    if not detected_notes:
        return []

    ordered = sorted(
        detected_notes,
        key=lambda x: (float(x.get("start_time", 0.0)), int(x["midi"])),
    )

    clusters: list[dict[str, Any]] = []
    cur_events: list[dict[str, Any]] = []
    cur_seen_midis: set[int] = set()
    anchor_time = 0.0

    for idx, ev in enumerate(ordered):
        t = float(ev.get("start_time", 0.0))
        midi = int(ev["midi"])
        ev_copy = {**ev, "_event_id": idx, "midi": midi, "start_time": t}

        if not cur_events:
            anchor_time = t
            cur_events = [ev_copy]
            cur_seen_midis = {midi}
            continue

        if (t - anchor_time) <= onset_tol_sec:
            if midi not in cur_seen_midis:
                cur_events.append(ev_copy)
                cur_seen_midis.add(midi)
        else:
            clusters.append(
                {
                    "time": anchor_time,
                    "events": sorted(cur_events, key=lambda x: x["midi"]),
                    "midi_set": frozenset(cur_seen_midis),
                }
            )
            anchor_time = t
            cur_events = [ev_copy]
            cur_seen_midis = {midi}

    if cur_events:
        clusters.append(
            {
                "time": anchor_time,
                "events": sorted(cur_events, key=lambda x: x["midi"]),
                "midi_set": frozenset(cur_seen_midis),
            }
        )

    return clusters


def group_score_notes_into_clusters(
    score_notes: list[dict[str, Any]],
    beat_tol: float = 0.08,
) -> list[dict[str, Any]]:
    """
    Group simultaneous chord or grace-note events in MusicXML roll_data into clusters anchored
    by beat position, while keeping distinct rhythmic subdivisions (e.g. 32nd-note runs) separate.
    """
    if not score_notes:
        return []

    ordered = sorted(
        score_notes,
        key=lambda x: (float(x.get("start_beat", 0.0)), int(x["midi"])),
    )

    clusters: list[dict[str, Any]] = []
    cur_events: list[dict[str, Any]] = []
    anchor_beat = 0.0

    for ev in ordered:
        b = float(ev.get("start_beat", 0.0))
        midi = int(ev["midi"])
        ev_copy = {**ev, "midi": midi, "start_beat": b}

        if not cur_events:
            anchor_beat = b
            cur_events = [ev_copy]
            continue

        if (b - anchor_beat) <= beat_tol:
            cur_events.append(ev_copy)
        else:
            clusters.append(
                {
                    "beat": anchor_beat,
                    "events": sorted(cur_events, key=lambda x: x["midi"]),
                    "midi_set": frozenset(int(x["midi"]) for x in cur_events),
                }
            )
            anchor_beat = b
            cur_events = [ev_copy]

    if cur_events:
        clusters.append(
            {
                "beat": anchor_beat,
                "events": sorted(cur_events, key=lambda x: x["midi"]),
                "midi_set": frozenset(int(x["midi"]) for x in cur_events),
            }
        )

    return clusters


def _cluster_distance(a_midis: frozenset[int], s_midis: frozenset[int]) -> float:
    """Order-invariant chord/cluster dissimilarity in [0.0, 1.0]."""
    if not a_midis or not s_midis:
        return 1.0
    if a_midis == s_midis:
        return 0.0

    inter = len(a_midis & s_midis)
    union = len(a_midis | s_midis)
    dist = 1.0 - (inter / union)

    # Mild partial credit for octave/semitone near-misses when no exact match covers a score note
    unmatched_s = s_midis - a_midis
    unmatched_a = a_midis - s_midis
    if unmatched_s and unmatched_a:
        near_hits = sum(
            1
            for sm in unmatched_s
            if any(abs(sm - am) in (1, 12) for am in unmatched_a)
        )
        dist = max(0.0, dist - 0.15 * (near_hits / union))
    return float(dist)


def _compute_cost_matrix(
    audio_clusters: list[dict[str, Any]],
    score_clusters: list[dict[str, Any]],
) -> np.ndarray:
    n = len(audio_clusters)
    m = len(score_clusters)
    cost = np.empty((n, m), dtype=np.float64)
    for i, ac in enumerate(audio_clusters):
        a_set = ac["midi_set"]
        for j, sc in enumerate(score_clusters):
            cost[i, j] = _cluster_distance(a_set, sc["midi_set"])
    return cost


def _compute_cover_cost_matrix(
    audio_clusters: list[dict[str, Any]],
    score_clusters: list[dict[str, Any]],
) -> np.ndarray:
    """
    Melody-anchored + Pitch-Class LH cost matrix for Cover / Free-Accompaniment mode:
    Right-hand melody notes match on exact MIDI while Left-hand accompaniment matches on
    pitch class (midi % 12) with forgiving weighting when the player simplifies arpeggios.
    """
    n = len(audio_clusters)
    m = len(score_clusters)
    cost = np.empty((n, m), dtype=np.float64)

    sc_meta = []
    for sc in score_clusters:
        rh_set = frozenset(int(e["midi"]) for e in sc["events"] if int(e.get("part_index", 0)) == 0)
        lh_pcs = frozenset(int(e["midi"]) % 12 for e in sc["events"] if int(e.get("part_index", 0)) != 0)
        sc_meta.append((rh_set, lh_pcs))

    for i, ac in enumerate(audio_clusters):
        a_set = ac["midi_set"]
        a_pcs = frozenset(x % 12 for x in a_set)
        for j, (rh_set, lh_pcs) in enumerate(sc_meta):
            if rh_set and lh_pcs:
                rh_hits = len(a_set & rh_set) / len(rh_set)
                lh_hits = len(a_pcs & lh_pcs) / len(lh_pcs)
                sim = 0.72 * rh_hits + 0.28 * lh_hits
                cost[i, j] = max(0.0, 1.0 - sim)
            elif rh_set:
                rh_hits = len(a_set & rh_set) / len(rh_set)
                extra_hi = sum(1 for x in a_set if x not in rh_set and x >= min(rh_set) - 2)
                sim = rh_hits - 0.18 * min(extra_hi, 2)
                cost[i, j] = min(1.0, max(0.0, 1.0 - sim))
            elif lh_pcs:
                # Pure accompaniment beat (e.g. LH arpeggio fill while RH sustains)
                lh_hits = len(a_pcs & lh_pcs) / max(min(len(a_pcs), len(lh_pcs)), 1)
                cost[i, j] = max(0.08, 1.0 - 0.85 * lh_hits)
            else:
                cost[i, j] = 1.0
    return cost


def _build_harmonic_profile(
    score_notes: list[dict[str, Any]],
) -> tuple[dict[int, set[int]], dict[int, int]]:
    """
    Infer per-measure consonant chord pitch-classes (0..11) and accompaniment register ceiling
    so custom Left-Hand patterns (octave shifts, Alberti 1-5-8-5, block chords) in the right
    harmony are accepted while out-of-chord wrong notes are still flagged.
    """
    pc_counts: dict[int, int] = {}
    by_measure: dict[int, list[dict[str, Any]]] = {}
    for n in score_notes:
        midi = int(n["midi"])
        pc = midi % 12
        pc_counts[pc] = pc_counts.get(pc, 0) + 1
        by_measure.setdefault(int(n.get("measure", 1)), []).append(n)

    scale_pcs = {pc for pc, cnt in pc_counts.items() if cnt >= 2} or set(pc_counts.keys())

    valid_pcs_by_m: dict[int, set[int]] = {}
    lh_ceiling_by_m: dict[int, int] = {}

    for m_num, m_notes in by_measure.items():
        lh_m = [n for n in m_notes if int(n.get("part_index", 0)) != 0]
        rh_m = [n for n in m_notes if int(n.get("part_index", 0)) == 0]

        pcs = {int(n["midi"]) % 12 for n in lh_m}
        for rn in rh_m:
            if float(rn.get("duration_beats", 0.5)) >= 1.0 or not lh_m:
                pcs.add(int(rn["midi"]) % 12)

        if lh_m:
            bass_root_pc = min(int(n["midi"]) for n in lh_m) % 12
            for interval in (3, 4, 7):
                cand_pc = (bass_root_pc + interval) % 12
                if cand_pc in scale_pcs:
                    pcs.add(cand_pc)

        if not pcs:
            pcs = set(scale_pcs)
        valid_pcs_by_m[m_num] = pcs

        if lh_m and rh_m:
            max_lh = max(int(n["midi"]) for n in lh_m)
            min_rh = min(int(n["midi"]) for n in rh_m)
            # Allow LH voicings up to C4-E4 (~64) or max_lh+3, but never into high RH melody register
            lh_ceiling_by_m[m_num] = min(max(max_lh + 3, min_rh - 1, 64), max(min_rh, 65))
        elif rh_m:
            min_rh = min(int(n["midi"]) for n in rh_m)
            lh_ceiling_by_m[m_num] = max(min_rh - 1, 62)
        elif lh_m:
            lh_ceiling_by_m[m_num] = max(max(int(n["midi"]) for n in lh_m) + 5, 67)
        else:
            lh_ceiling_by_m[m_num] = 64

    return valid_pcs_by_m, lh_ceiling_by_m


def _iterative_dtw(cost_matrix: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """
    Compute cumulative distance and warp path using iterative librosa.sequence.dtw,
    falling back to pure-NumPy iterative DP only if librosa is not installed.
    Returns (total_cost, forward_warp_path).
    """
    try:
        import librosa

        D, wp = librosa.sequence.dtw(C=cost_matrix)
        total_cost = float(D[-1, -1])
        forward_path = [(int(i), int(j)) for i, j in wp[::-1]]
        return total_cost, forward_path
    except ImportError:
        n, m = cost_matrix.shape
        dp = np.full((n, m), np.inf, dtype=np.float64)
        back: list[list[tuple[int, int] | None]] = [[None] * m for _ in range(n)]
        dp[0, 0] = cost_matrix[0, 0]
        for i in range(1, n):
            dp[i, 0] = dp[i - 1, 0] + cost_matrix[i, 0]
            back[i][0] = (i - 1, 0)
        for j in range(1, m):
            dp[0, j] = dp[0, j - 1] + cost_matrix[0, j]
            back[0][j] = (0, j - 1)
        for i in range(1, n):
            for j in range(1, m):
                cands = (
                    (dp[i - 1, j - 1], (i - 1, j - 1)),
                    (dp[i - 1, j], (i - 1, j)),
                    (dp[i, j - 1], (i, j - 1)),
                )
                best_val, best_prev = min(cands, key=lambda x: x[0])
                dp[i, j] = cost_matrix[i, j] + best_val
                back[i][j] = best_prev

        path: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = (n - 1, m - 1)
        while cur is not None:
            path.append(cur)
            cur = back[cur[0]][cur[1]]
        path.reverse()
        return float(dp[-1, -1]), path


class ScoreFollower:
    """
    Uses polyphonic onset clustering and iterative Dynamic Time Warping (librosa.sequence.dtw)
    to locate matching 1..4-measure excerpts and grade performed notes in temporal order.
    """

    def __init__(
        self,
        onset_tol_sec: float = 0.055,
        beat_tol: float = 0.08,
        fast_run_tol_sec: float = 0.060,
        max_window_measures: int = 160,
        rejection_threshold: float = 0.65,
    ):
        self.onset_tol_sec = onset_tol_sec
        self.beat_tol = beat_tol
        self.fast_run_tol_sec = fast_run_tol_sec
        self.max_window_measures = max_window_measures
        self.rejection_threshold = rejection_threshold

    def find_target_region(
        self,
        detected_notes: list[dict[str, Any]],
        roll_data: dict[str, Any],
        hand: str = "both",
    ) -> dict[str, Any]:
        """
        Locate the best-matching contiguous measure window (1..max_window_measures bars)
        inside roll_data for detected_notes, returning measure bounds and confidence.
        """
        raw_notes = (roll_data or {}).get("notes") or []
        mode = (hand or "both").strip().lower()
        is_cover = mode == "cover"
        score_notes = filter_score_notes_by_hand(raw_notes, hand="both" if is_cover else mode)
        eff_detected = filter_detected_notes_for_hand(detected_notes, raw_notes, hand=mode)
        if not score_notes:
            return {
                "measure_start": 1,
                "measure_end": 1,
                "similarity": 0.0,
                "distance": 1.0,
                "matched": False,
                "empty_hand": bool(raw_notes),
            }

        measure_map: dict[int, list[dict[str, Any]]] = {}
        for note in score_notes:
            measure_map.setdefault(int(note["measure"]), []).append(note)

        sorted_measures = sorted(measure_map.keys())
        if not eff_detected:
            m0 = sorted_measures[0]
            return {
                "measure_start": m0,
                "measure_end": m0,
                "similarity": 0.0,
                "distance": 1.0,
                "matched": False,
                "empty_hand": False,
            }

        audio_clusters = group_audio_notes_into_clusters(eff_detected, onset_tol_sec=self.onset_tol_sec)
        n_audio = len(audio_clusters)
        if n_audio == 0:
            m0 = sorted_measures[0]
            return {
                "measure_start": m0,
                "measure_end": m0,
                "similarity": 0.0,
                "distance": 1.0,
                "matched": False,
                "empty_hand": False,
            }

        # Pre-group clusters per single measure so sliding windows compose cheaply
        clusters_by_measure = {
            m: group_score_notes_into_clusters(measure_map[m], beat_tol=self.beat_tol)
            for m in sorted_measures
        }

        best_start = sorted_measures[0]
        best_end = sorted_measures[0]
        best_cost = float("inf")

        num_measures = len(sorted_measures)
        min_compatible = max(1, int(n_audio * (0.25 if is_cover else 0.35)) - 1)
        max_compatible = max(int(n_audio * (2.8 if is_cover else 2.2)) + 4, n_audio + 6)
        len_weight = 0.20 if is_cover else 0.35
        cost_fn = _compute_cover_cost_matrix if is_cover else _compute_cost_matrix

        for i in range(num_measures):
            win_clusters: list[dict[str, Any]] = []
            for win_len in range(1, min(self.max_window_measures, num_measures - i) + 1):
                m_end = sorted_measures[i + win_len - 1]
                # Only span contiguous measure indices in the score
                if win_len > 1 and m_end - sorted_measures[i + win_len - 2] > 2:
                    break
                win_clusters.extend(clusters_by_measure[m_end])
                n_score = len(win_clusters)
                if n_score == 0 or n_score < min_compatible:
                    continue
                if n_score > max_compatible:
                    break

                cost_matrix = cost_fn(audio_clusters, win_clusters)
                total_cost, wp = _iterative_dtw(cost_matrix)
                avg_dtw = total_cost / max(len(wp), 1)
                len_penalty = len_weight * abs(n_audio - n_score) / max(n_audio, n_score)
                combined_cost = avg_dtw + len_penalty

                if combined_cost < best_cost:
                    best_cost = combined_cost
                    best_start = sorted_measures[i]
                    best_end = m_end

        if best_cost == float("inf"):
            all_clusters = [c for m in sorted_measures for c in clusters_by_measure[m]]
            if all_clusters and n_audio > len(all_clusters):
                cm = cost_fn(audio_clusters, all_clusters)
                total_cost, wp = _iterative_dtw(cm)
                avg_dtw = total_cost / max(len(wp), 1)
                len_penalty = len_weight * abs(n_audio - len(all_clusters)) / max(n_audio, len(all_clusters))
                best_cost = avg_dtw + len_penalty
                best_start = sorted_measures[0]
                best_end = sorted_measures[-1]
            else:
                for m in sorted_measures:
                    sc = clusters_by_measure[m]
                    if not sc:
                        continue
                    cm = cost_fn(audio_clusters, sc)
                    total_cost, wp = _iterative_dtw(cm)
                    avg_dtw = total_cost / max(len(wp), 1)
                    len_penalty = len_weight * abs(n_audio - len(sc)) / max(n_audio, len(sc))
                    combined = avg_dtw + len_penalty
                    if combined < best_cost:
                        best_cost = combined
                        best_start = m
                        best_end = m

        # In Cover mode, cross-check pure melody alignment so simplified/dense LH never skews end measure
        if is_cover:
            rh_only_notes = filter_score_notes_by_hand(raw_notes, hand="rh")
            lh_only_notes = filter_score_notes_by_hand(raw_notes, hand="lh")
            if rh_only_notes and lh_only_notes:
                mel_res = self.find_target_region(detected_notes, roll_data, hand="rh")
                if mel_res["matched"] and mel_res["distance"] + 0.04 < best_cost:
                    best_start = int(mel_res["measure_start"])
                    best_end = int(mel_res["measure_end"])
                    best_cost = float(mel_res["distance"])

        clamped_cost = min(max(float(best_cost), 0.0), 1.0)
        similarity = round(max(0.0, 1.0 - clamped_cost), 3)
        return {
            "measure_start": best_start,
            "measure_end": best_end,
            "similarity": similarity,
            "distance": round(clamped_cost, 3),
            "matched": clamped_cost <= self.rejection_threshold,
            "empty_hand": False,
        }

    def find_target_measure(
        self,
        detected_notes: list[dict[str, Any]],
        roll_data: dict[str, Any],
        hand: str = "both",
    ) -> int:
        """Backward-compatible helper returning the starting matched measure number."""
        res = self.find_target_region(detected_notes, roll_data, hand=hand)
        return int(res["measure_start"])

    def grade_region(
        self,
        detected_notes: list[dict[str, Any]],
        target_score_notes: list[dict[str, Any]],
        midi_spelling: dict[int, str] | None = None,
        leading_notes: list[dict[str, Any]] | None = None,
        trailing_notes: list[dict[str, Any]] | None = None,
        accompaniment_mode: str = "strict",
        full_score_notes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Align detected audio notes against target score notes in temporal order using DTW,
        allowing minor <=60ms ordering tolerance inside simultaneous chords or fast runs
        without collapsing note multiplicity.
        - accompaniment_mode="strict": both hands require exact MIDI note-for-note matching.
        - accompaniment_mode="harmonic" ("Cover / Đệm tự do"): Right Hand requires exact MIDI
          melody matching while Left Hand evaluates chord/pitch-class harmony per measure.
        """
        is_harmonic_lh = (accompaniment_mode or "strict").strip().lower() == "harmonic"
        spelling = dict(midi_spelling or {})
        for group in (target_score_notes, leading_notes or [], trailing_notes or []):
            for n in group:
                m = int(n["midi"])
                if m not in spelling and n.get("note"):
                    spelling[m] = str(n["note"])

        audio_clusters = group_audio_notes_into_clusters(detected_notes, onset_tol_sec=self.onset_tol_sec)
        score_clusters = group_score_notes_into_clusters(target_score_notes, beat_tol=self.beat_tol)

        def _fmt(midi_val: int) -> dict[str, Any]:
            return {"midi": midi_val, "note": spelling.get(midi_val, _midi_to_ascii(midi_val))}

        measure_bounds: dict[int, tuple[float, float]] = {}
        for n in target_score_notes:
            m_num = int(n.get("measure", 1))
            sb = float(n.get("start_beat", 0.0))
            eb = sb + max(float(n.get("duration_beats", 0.25)), 0.1)
            if m_num not in measure_bounds:
                measure_bounds[m_num] = (sb, eb)
            else:
                prev_s, prev_e = measure_bounds[m_num]
                measure_bounds[m_num] = (min(prev_s, sb), max(prev_e, eb))
        sorted_m_bounds = sorted(measure_bounds.items(), key=lambda x: x[1][0])

        def _measure_at_beat(beat_val: float) -> int:
            if not sorted_m_bounds:
                return 1
            chosen = sorted_m_bounds[0][0]
            for m_num, (sb, _) in sorted_m_bounds:
                if beat_val + 0.02 >= sb:
                    chosen = m_num
                else:
                    break
            return chosen

        def _build_measure_summaries(
            feedback: list[dict[str, Any]],
            ghosts: list[dict[str, Any]],
        ) -> list[dict[str, Any]]:
            summaries: list[dict[str, Any]] = []
            for m_num, (sb, eb) in sorted(measure_bounds.items()):
                m_fb = [f for f in feedback if f["measure"] == m_num]
                c_cnt = sum(1 for f in m_fb if f["status"] == "correct")
                ms_cnt = sum(1 for f in m_fb if f["status"] == "missing")
                ex_cnt = sum(1 for g in ghosts if g["measure"] == m_num)
                denom_m = 2 * c_cnt + ms_cnt + ex_cnt
                acc_m = round((2.0 * c_cnt) / denom_m, 3) if denom_m > 0 else 1.0
                if ms_cnt == 0 and ex_cnt == 0:
                    st = "good"
                elif acc_m >= 0.85 and ex_cnt <= 1:
                    st = "good"
                elif acc_m >= 0.55:
                    st = "warn"
                else:
                    st = "bad"
                summaries.append(
                    {
                        "measure": m_num,
                        "start_beat": round(sb, 4),
                        "end_beat": round(eb, 4),
                        "correct": c_cnt,
                        "missing": ms_cnt,
                        "extra": ex_cnt,
                        "accuracy": acc_m,
                        "status": st,
                    }
                )
            return summaries

        if not score_clusters:
            extras = [ev for ac in audio_clusters for ev in ac["events"]]
            ghosts = [
                {
                    "midi": int(e["midi"]),
                    "note": _fmt(int(e["midi"]))["note"],
                    "start_beat": round(idx * 0.5, 4),
                    "duration_beats": 0.28,
                    "measure": 1,
                }
                for idx, e in enumerate(extras)
            ]
            return {
                "correct_events": [],
                "missing_events": [],
                "extra_events": [_fmt(int(e["midi"])) for e in extras],
                "note_feedback": [],
                "ghost_notes": ghosts,
                "measure_summaries": [],
                "sequence_accuracy": 0.0,
            }

        if not audio_clusters:
            missing = [ev for sc in score_clusters for ev in sc["events"]]
            fb = [
                {
                    "midi": int(e["midi"]),
                    "note": _fmt(int(e["midi"]))["note"],
                    "start_beat": round(float(e.get("start_beat", 0.0)), 4),
                    "duration_beats": round(float(e.get("duration_beats", 0.25)), 4),
                    "measure": int(e.get("measure", 1)),
                    "part_index": int(e.get("part_index", 0)),
                    "status": "missing",
                }
                for e in missing
            ]
            return {
                "correct_events": [],
                "missing_events": [_fmt(int(e["midi"])) for e in missing],
                "extra_events": [],
                "note_feedback": fb,
                "ghost_notes": [],
                "measure_summaries": _build_measure_summaries(fb, []),
                "sequence_accuracy": 0.0,
            }

        cost_fn = _compute_cover_cost_matrix if is_harmonic_lh else _compute_cost_matrix
        cost_matrix = cost_fn(audio_clusters, score_clusters)
        _, wp = _iterative_dtw(cost_matrix)

        aligned_by_score: dict[int, list[int]] = {j: [] for j in range(len(score_clusters))}
        aligned_by_audio: dict[int, list[int]] = {i: [] for i in range(len(audio_clusters))}
        for a_idx, s_idx in wp:
            if a_idx not in aligned_by_score[s_idx]:
                aligned_by_score[s_idx].append(a_idx)
            if s_idx not in aligned_by_audio[a_idx]:
                aligned_by_audio[a_idx].append(s_idx)

        consumed_audio_ids: set[int] = set()
        matched_audio_indices: list[int] = []
        correct_events: list[dict[str, Any]] = []
        missing_events: list[dict[str, Any]] = []
        note_feedback: list[dict[str, Any]] = []
        pending_lh_by_measure: dict[int, list[dict[str, Any]]] = {}
        played_lh_count_by_measure: dict[int, int] = {}
        played_lh_pcs_by_measure: dict[int, set[int]] = {}

        # Pass 1: Match RH melody strictly (and exact LH hits first so exact LH bars turn green)
        for s_idx, sc in enumerate(score_clusters):
            base_indices = sorted(aligned_by_score[s_idx])
            cand_indices = list(base_indices)
            # Permit fast <=60ms neighboring audio events (rapid grace/32nd runs & slight hand leads)
            for a_idx in base_indices:
                t_ref = audio_clusters[a_idx]["time"]
                if a_idx - 1 >= 0 and abs(t_ref - audio_clusters[a_idx - 1]["time"]) <= self.fast_run_tol_sec:
                    if (a_idx - 1) not in cand_indices:
                        cand_indices.append(a_idx - 1)
                if a_idx + 1 < len(audio_clusters) and abs(audio_clusters[a_idx + 1]["time"] - t_ref) <= self.fast_run_tol_sec:
                    if (a_idx + 1) not in cand_indices:
                        cand_indices.append(a_idx + 1)
            cand_indices.sort()

            ordered_expected = sorted(
                sc["events"],
                key=lambda ev: (0 if int(ev.get("part_index", 0)) == 0 else 1, int(ev["midi"])),
            )

            for expected_ev in ordered_expected:
                exp_midi = int(expected_ev["midi"])
                part_idx = int(expected_ev.get("part_index", 0))
                m_num = int(expected_ev.get("measure", 1))
                matched_id: int | None = None
                matched_a_idx: int | None = None
                for a_idx in cand_indices:
                    for aud_ev in audio_clusters[a_idx]["events"]:
                        eid = int(aud_ev["_event_id"])
                        if eid not in consumed_audio_ids and int(aud_ev["midi"]) == exp_midi:
                            matched_id = eid
                            matched_a_idx = a_idx
                            break
                    if matched_id is not None:
                        break

                is_ok = matched_id is not None
                if is_ok:
                    consumed_audio_ids.add(matched_id)  # type: ignore[arg-type]
                    matched_audio_indices.append(matched_a_idx)  # type: ignore[arg-type]
                    correct_events.append(_fmt(exp_midi))
                    if part_idx != 0:
                        played_lh_count_by_measure[m_num] = played_lh_count_by_measure.get(m_num, 0) + 1
                        played_lh_pcs_by_measure.setdefault(m_num, set()).add(exp_midi % 12)
                    note_feedback.append(
                        {
                            "midi": exp_midi,
                            "note": _fmt(exp_midi)["note"],
                            "start_beat": round(float(expected_ev.get("start_beat", sc["beat"])), 4),
                            "duration_beats": round(float(expected_ev.get("duration_beats", 0.25)), 4),
                            "measure": m_num,
                            "part_index": part_idx,
                            "status": "correct",
                        }
                    )
                elif is_harmonic_lh and part_idx != 0:
                    pending_lh_by_measure.setdefault(m_num, []).append(
                        {
                            "midi": exp_midi,
                            "start_beat": round(float(expected_ev.get("start_beat", sc["beat"])), 4),
                            "duration_beats": round(float(expected_ev.get("duration_beats", 0.25)), 4),
                            "measure": m_num,
                            "part_index": part_idx,
                        }
                    )
                else:
                    missing_events.append(_fmt(exp_midi))
                    note_feedback.append(
                        {
                            "midi": exp_midi,
                            "note": _fmt(exp_midi)["note"],
                            "start_beat": round(float(expected_ev.get("start_beat", sc["beat"])), 4),
                            "duration_beats": round(float(expected_ev.get("duration_beats", 0.25)), 4),
                            "measure": m_num,
                            "part_index": part_idx,
                            "status": "missing",
                        }
                    )

        # Absorb legitimate boundary pickup (measure_start - 1) and carry-over downbeat (measure_end + 1)
        if matched_audio_indices:
            first_matched_a = min(matched_audio_indices)
            last_matched_a = max(matched_audio_indices)

            if trailing_notes:
                trailing_clusters = group_score_notes_into_clusters(trailing_notes, beat_tol=self.beat_tol)
                prev_beat = score_clusters[-1]["beat"]
                prev_time = audio_clusters[last_matched_a]["time"]
                for tc in trailing_clusters:
                    min_time = prev_time + (0.02 if (tc["beat"] - prev_beat) > 0.25 else -self.fast_run_tol_sec)
                    tc_matched_times: list[float] = []
                    for expected_ev in tc["events"]:
                        exp_midi = int(expected_ev["midi"])
                        matched_id = None
                        matched_time = 0.0
                        for a_idx in range(last_matched_a, len(audio_clusters)):
                            ac = audio_clusters[a_idx]
                            if ac["time"] < min_time:
                                continue
                            for aud_ev in ac["events"]:
                                eid = int(aud_ev["_event_id"])
                                if eid not in consumed_audio_ids and int(aud_ev["midi"]) == exp_midi:
                                    matched_id = eid
                                    matched_time = ac["time"]
                                    break
                            if matched_id is not None:
                                break
                        if matched_id is not None:
                            consumed_audio_ids.add(matched_id)
                            tc_matched_times.append(matched_time)
                            correct_events.append(_fmt(exp_midi))
                            note_feedback.append(
                                {
                                    "midi": exp_midi,
                                    "note": _fmt(exp_midi)["note"],
                                    "start_beat": round(float(expected_ev.get("start_beat", tc["beat"])), 4),
                                    "duration_beats": round(float(expected_ev.get("duration_beats", 0.25)), 4),
                                    "measure": int(expected_ev.get("measure", 1)),
                                    "part_index": int(expected_ev.get("part_index", 0)),
                                    "status": "correct",
                                }
                            )
                    if not tc_matched_times:
                        break
                    prev_beat = tc["beat"]
                    prev_time = min(tc_matched_times)

            if leading_notes:
                leading_clusters = group_score_notes_into_clusters(leading_notes, beat_tol=self.beat_tol)
                next_beat = score_clusters[0]["beat"]
                next_time = audio_clusters[first_matched_a]["time"]
                for lc in reversed(leading_clusters):
                    max_time = next_time - (0.02 if (next_beat - lc["beat"]) > 0.25 else -self.fast_run_tol_sec)
                    lc_matched_times: list[float] = []
                    for expected_ev in lc["events"]:
                        exp_midi = int(expected_ev["midi"])
                        matched_id = None
                        matched_time = 0.0
                        for a_idx in range(first_matched_a, -1, -1):
                            ac = audio_clusters[a_idx]
                            if ac["time"] > max_time:
                                continue
                            for aud_ev in ac["events"]:
                                eid = int(aud_ev["_event_id"])
                                if eid not in consumed_audio_ids and int(aud_ev["midi"]) == exp_midi:
                                    matched_id = eid
                                    matched_time = ac["time"]
                                    break
                            if matched_id is not None:
                                break
                        if matched_id is not None:
                            consumed_audio_ids.add(matched_id)
                            lc_matched_times.append(matched_time)
                            correct_events.append(_fmt(exp_midi))
                            note_feedback.append(
                                {
                                    "midi": exp_midi,
                                    "note": _fmt(exp_midi)["note"],
                                    "start_beat": round(float(expected_ev.get("start_beat", lc["beat"])), 4),
                                    "duration_beats": round(float(expected_ev.get("duration_beats", 0.25)), 4),
                                    "measure": int(expected_ev.get("measure", 1)),
                                    "part_index": int(expected_ev.get("part_index", 0)),
                                    "status": "correct",
                                }
                            )
                    if not lc_matched_times:
                        break
                    next_beat = lc["beat"]
                    next_time = max(lc_matched_times)

            note_feedback.sort(key=lambda x: (x["start_beat"], x["part_index"], x["midi"]))

        # Map each audio cluster to its estimated score beat along the warp path
        raw_audio_beats: list[float] = []
        for a_idx in range(len(audio_clusters)):
            s_list = aligned_by_audio.get(a_idx) or [0]
            avg_beat = sum(score_clusters[s]["beat"] for s in s_list) / len(s_list)
            raw_audio_beats.append(avg_beat)

        # Spread consecutive audio clusters that mapped onto the exact same score beat
        est_audio_beats = list(raw_audio_beats)
        i_run = 0
        while i_run < len(est_audio_beats):
            j_run = i_run + 1
            while j_run < len(est_audio_beats) and abs(est_audio_beats[j_run] - est_audio_beats[i_run]) < 1e-6:
                j_run += 1
            if j_run - i_run > 1:
                b0 = est_audio_beats[i_run]
                b1 = est_audio_beats[j_run] if j_run < len(est_audio_beats) else (b0 + 0.75)
                span = max(0.15, min(b1 - b0, 1.5))
                count = j_run - i_run
                for offset in range(count):
                    est_audio_beats[i_run + offset] = b0 + (offset / count) * span * 0.85
            i_run = j_run

        extra_events: list[dict[str, Any]] = []
        ghost_notes: list[dict[str, Any]] = []

        if is_harmonic_lh:
            ref_harmony_notes = list(full_score_notes or []) or (
                list(target_score_notes) + list(leading_notes or []) + list(trailing_notes or [])
            )
            valid_pcs_by_m, lh_ceiling_by_m = _build_harmonic_profile(ref_harmony_notes)

            for a_idx, ac in enumerate(audio_clusters):
                est_b = est_audio_beats[a_idx]
                est_m = _measure_at_beat(est_b)
                # Also allow slight anticipation/carry-over within 0.45 beats of adjacent measure barline
                cand_measures = [est_m]
                cur_bounds = measure_bounds.get(est_m)
                if cur_bounds:
                    if est_b - cur_bounds[0] <= 0.45 and (est_m - 1) in valid_pcs_by_m:
                        cand_measures.append(est_m - 1)
                    if cur_bounds[1] - est_b <= 0.45 and (est_m + 1) in valid_pcs_by_m:
                        cand_measures.append(est_m + 1)

                for aud_ev in ac["events"]:
                    eid = int(aud_ev["_event_id"])
                    if eid in consumed_audio_ids:
                        continue
                    m_val = int(aud_ev["midi"])
                    pc = m_val % 12
                    matched_harm_m: int | None = None
                    for cm in cand_measures:
                        ceil_m = lh_ceiling_by_m.get(cm, 64)
                        if m_val <= ceil_m and pc in valid_pcs_by_m.get(cm, set()):
                            matched_harm_m = cm
                            break
                    if matched_harm_m is not None:
                        consumed_audio_ids.add(eid)
                        correct_events.append(_fmt(m_val))
                        played_lh_count_by_measure[est_m] = played_lh_count_by_measure.get(est_m, 0) + 1
                        played_lh_pcs_by_measure.setdefault(est_m, set()).add(pc)

            # Resolve deferred sheet LH notes:
            # - Light up sheet LH notes whose pitch class was covered in that measure
            # - Leave rearranged/omitted arpeggio tones unpenalized if the player played valid LH harmony
            # - Flag only the bass root if the player completely dropped Left Hand in a measure
            for m_num, pend_list in sorted(pending_lh_by_measure.items()):
                covered_pcs = played_lh_pcs_by_measure.get(m_num, set())
                lh_cnt = played_lh_count_by_measure.get(m_num, 0)
                if lh_cnt > 0:
                    for pev in pend_list:
                        if (pev["midi"] % 12) in covered_pcs:
                            note_feedback.append(
                                {
                                    "midi": pev["midi"],
                                    "note": _fmt(pev["midi"])["note"],
                                    "start_beat": pev["start_beat"],
                                    "duration_beats": pev["duration_beats"],
                                    "measure": pev["measure"],
                                    "part_index": pev["part_index"],
                                    "status": "correct",
                                }
                            )
                elif pend_list:
                    bass_ev = min(pend_list, key=lambda x: (x["start_beat"], x["midi"]))
                    missing_events.append(_fmt(bass_ev["midi"]))
                    note_feedback.append(
                        {
                            "midi": bass_ev["midi"],
                            "note": _fmt(bass_ev["midi"])["note"],
                            "start_beat": bass_ev["start_beat"],
                            "duration_beats": bass_ev["duration_beats"],
                            "measure": bass_ev["measure"],
                            "part_index": bass_ev["part_index"],
                            "status": "missing",
                        }
                    )

            note_feedback.sort(key=lambda x: (x["start_beat"], x["part_index"], x["midi"]))

        for a_idx, ac in enumerate(audio_clusters):
            est_b = est_audio_beats[a_idx]
            est_m = _measure_at_beat(est_b)
            for aud_ev in ac["events"]:
                if int(aud_ev["_event_id"]) not in consumed_audio_ids:
                    m_val = int(aud_ev["midi"])
                    fmt_item = _fmt(m_val)
                    extra_events.append(fmt_item)
                    ghost_notes.append(
                        {
                            "midi": m_val,
                            "note": fmt_item["note"],
                            "start_beat": round(est_b, 4),
                            "duration_beats": 0.28,
                            "measure": est_m,
                        }
                    )

        tp = len(correct_events)
        denom = tp + len(missing_events) + len(extra_events)
        seq_f1 = round((2.0 * tp) / (2.0 * tp + len(missing_events) + len(extra_events)), 3) if denom else 1.0

        return {
            "correct_events": correct_events,
            "missing_events": missing_events,
            "extra_events": extra_events,
            "note_feedback": note_feedback,
            "ghost_notes": ghost_notes,
            "measure_summaries": _build_measure_summaries(note_feedback, ghost_notes),
            "sequence_accuracy": seq_f1,
        }
