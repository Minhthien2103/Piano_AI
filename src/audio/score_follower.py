from typing import Any

import numpy as np

_PITCH_CLASSES_ASCII = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _midi_to_ascii(midi_num: int) -> str:
    octave = (int(midi_num) // 12) - 1
    return f"{_PITCH_CLASSES_ASCII[int(midi_num) % 12]}{octave}"


def filter_score_notes_by_hand(notes: list[dict[str, Any]], hand: str = "both") -> list[dict[str, Any]]:
    """Filter score roll notes by hand ('both', 'rh', or 'lh')."""
    mode = (hand or "both").strip().lower()
    if mode == "rh":
        return [n for n in notes if int(n.get("part_index", 0)) == 0]
    if mode == "lh":
        return [n for n in notes if int(n.get("part_index", 0)) != 0]
    return list(notes)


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
        max_window_measures: int = 32,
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
        score_notes = filter_score_notes_by_hand(raw_notes, hand=hand)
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
        if not detected_notes:
            m0 = sorted_measures[0]
            return {
                "measure_start": m0,
                "measure_end": m0,
                "similarity": 0.0,
                "distance": 1.0,
                "matched": False,
                "empty_hand": False,
            }

        audio_clusters = group_audio_notes_into_clusters(detected_notes, onset_tol_sec=self.onset_tol_sec)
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
        min_compatible = max(1, int(n_audio * 0.35) - 1)
        max_compatible = max(int(n_audio * 2.2) + 2, n_audio + 6)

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

                cost_matrix = _compute_cost_matrix(audio_clusters, win_clusters)
                total_cost, wp = _iterative_dtw(cost_matrix)
                avg_dtw = total_cost / max(len(wp), 1)
                len_penalty = 0.35 * abs(n_audio - n_score) / max(n_audio, n_score)
                combined_cost = avg_dtw + len_penalty

                if combined_cost < best_cost:
                    best_cost = combined_cost
                    best_start = sorted_measures[i]
                    best_end = m_end

        if best_cost == float("inf"):
            all_clusters = [c for m in sorted_measures for c in clusters_by_measure[m]]
            if all_clusters and n_audio > len(all_clusters):
                cm = _compute_cost_matrix(audio_clusters, all_clusters)
                total_cost, wp = _iterative_dtw(cm)
                avg_dtw = total_cost / max(len(wp), 1)
                len_penalty = 0.35 * abs(n_audio - len(all_clusters)) / max(n_audio, len(all_clusters))
                best_cost = avg_dtw + len_penalty
                best_start = sorted_measures[0]
                best_end = sorted_measures[-1]
            else:
                for m in sorted_measures:
                    sc = clusters_by_measure[m]
                    if not sc:
                        continue
                    cm = _compute_cost_matrix(audio_clusters, sc)
                    total_cost, wp = _iterative_dtw(cm)
                    avg_dtw = total_cost / max(len(wp), 1)
                    len_penalty = 0.35 * abs(n_audio - len(sc)) / max(n_audio, len(sc))
                    combined = avg_dtw + len_penalty
                    if combined < best_cost:
                        best_cost = combined
                        best_start = m
                        best_end = m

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
    ) -> dict[str, Any]:
        """
        Align detected audio notes against target score notes in temporal order using DTW,
        allowing minor <=60ms ordering tolerance inside simultaneous chords or fast runs
        without collapsing note multiplicity. Optional leading_notes / trailing_notes absorb
        pickup notes just before measure_start and resolved downbeat/carry-over notes just
        after measure_end without penalizing unplayed notes in adjacent measures.
        """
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

        cost_matrix = _compute_cost_matrix(audio_clusters, score_clusters)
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

            for expected_ev in sc["events"]:
                exp_midi = int(expected_ev["midi"])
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
                else:
                    missing_events.append(_fmt(exp_midi))

                note_feedback.append(
                    {
                        "midi": exp_midi,
                        "note": _fmt(exp_midi)["note"],
                        "start_beat": round(float(expected_ev.get("start_beat", sc["beat"])), 4),
                        "duration_beats": round(float(expected_ev.get("duration_beats", 0.25)), 4),
                        "measure": int(expected_ev.get("measure", 1)),
                        "part_index": int(expected_ev.get("part_index", 0)),
                        "status": "correct" if is_ok else "missing",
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
