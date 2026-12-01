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
    ) -> dict[str, Any]:
        """
        Align detected audio notes against target score notes in temporal order using DTW,
        allowing minor <=60ms ordering tolerance inside simultaneous chords or fast runs
        without collapsing note multiplicity.
        """
        spelling = dict(midi_spelling or {})
        for n in target_score_notes:
            m = int(n["midi"])
            if m not in spelling and n.get("note"):
                spelling[m] = str(n["note"])

        audio_clusters = group_audio_notes_into_clusters(detected_notes, onset_tol_sec=self.onset_tol_sec)
        score_clusters = group_score_notes_into_clusters(target_score_notes, beat_tol=self.beat_tol)

        def _fmt(midi_val: int) -> dict[str, Any]:
            return {"midi": midi_val, "note": spelling.get(midi_val, _midi_to_ascii(midi_val))}

        if not score_clusters:
            extras = [ev for ac in audio_clusters for ev in ac["events"]]
            return {
                "correct_events": [],
                "missing_events": [],
                "extra_events": [_fmt(int(e["midi"])) for e in extras],
                "sequence_accuracy": 0.0,
            }

        if not audio_clusters:
            missing = [ev for sc in score_clusters for ev in sc["events"]]
            return {
                "correct_events": [],
                "missing_events": [_fmt(int(e["midi"])) for e in missing],
                "extra_events": [],
                "sequence_accuracy": 0.0,
            }

        cost_matrix = _compute_cost_matrix(audio_clusters, score_clusters)
        _, wp = _iterative_dtw(cost_matrix)

        aligned_by_score: dict[int, list[int]] = {j: [] for j in range(len(score_clusters))}
        for a_idx, s_idx in wp:
            if a_idx not in aligned_by_score[s_idx]:
                aligned_by_score[s_idx].append(a_idx)

        consumed_audio_ids: set[int] = set()
        correct_events: list[dict[str, Any]] = []
        missing_events: list[dict[str, Any]] = []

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
                for a_idx in cand_indices:
                    for aud_ev in audio_clusters[a_idx]["events"]:
                        eid = int(aud_ev["_event_id"])
                        if eid not in consumed_audio_ids and int(aud_ev["midi"]) == exp_midi:
                            matched_id = eid
                            break
                    if matched_id is not None:
                        break

                if matched_id is not None:
                    consumed_audio_ids.add(matched_id)
                    correct_events.append(_fmt(exp_midi))
                else:
                    missing_events.append(_fmt(exp_midi))

        extra_events: list[dict[str, Any]] = []
        for ac in audio_clusters:
            for aud_ev in ac["events"]:
                if int(aud_ev["_event_id"]) not in consumed_audio_ids:
                    extra_events.append(_fmt(int(aud_ev["midi"])))

        tp = len(correct_events)
        denom = tp + len(missing_events) + len(extra_events)
        seq_f1 = round((2.0 * tp) / (2.0 * tp + len(missing_events) + len(extra_events)), 3) if denom else 1.0

        return {
            "correct_events": correct_events,
            "missing_events": missing_events,
            "extra_events": extra_events,
            "sequence_accuracy": seq_f1,
        }
