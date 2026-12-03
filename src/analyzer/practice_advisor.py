import music21
import statistics

class PracticeAdvisor:
    """Generates practice suggestions based on score analysis."""

    def get_hardest_measures(
        self,
        file_path: str,
        top_n: int = 5,
        score: music21.stream.Score | None = None,
    ) -> list[dict]:
        """
        Identify the hardest measures by note density and rhythmic complexity.
        Returns a list of dicts with measure number, part, and reason.
        """
        if score is None:
            score = music21.converter.parse(file_path)
        measure_scores = []

        parts = list(score.parts)
        for part_idx, part in enumerate(parts):
            raw_name = (part.partName or "").strip()
            if len(parts) == 2 and raw_name.lower() in {"", "piano", "pno", "unknown part"}:
                part_name = "Right Hand" if part_idx == 0 else "Left Hand"
            else:
                part_name = raw_name or f"Part {part_idx + 1}"

            for measure in part.getElementsByClass('Measure'):
                difficulty = 0
                reasons = []

                flat_notes = list(measure.flatten().notes)
                flat_all = list(measure.flatten().notesAndRests)

                # Note count
                note_count = len(flat_notes)
                difficulty += note_count * 0.5

                # Fast notes
                fast_notes = sum(
                    1 for n in flat_all
                    if hasattr(n, 'duration') and n.duration.quarterLength <= 0.25
                )
                if fast_notes > 0:
                    difficulty += fast_notes * 2
                    reasons.append(f"{fast_notes} fast notes (16th or shorter)")

                # Chords
                chords = [el for el in flat_notes if isinstance(el, music21.chord.Chord)]
                if chords:
                    avg_chord_size = statistics.mean([len(c.notes) for c in chords])
                    if avg_chord_size >= 3:
                        difficulty += avg_chord_size * 1.5
                        reasons.append(f"dense chords (avg {avg_chord_size:.1f} notes)")

                # Large intervals / hand spans
                for el in flat_notes:
                    if isinstance(el, music21.chord.Chord) and len(el.notes) >= 2:
                        pitches = sorted([n.pitch.midi for n in el.notes])
                        span = pitches[-1] - pitches[0]
                        if span > 12:
                            difficulty += (span - 12) * 0.5
                            reasons.append(f"wide hand span ({span} semitones)")
                            break

                if not reasons:
                    reasons.append(f"{note_count} notes")

                measure_scores.append({
                    "measure": measure.number,
                    "part": part_name,
                    "difficulty": round(difficulty, 1),
                    "reasons": reasons,
                })

        # Sort by difficulty descending and return top N
        measure_scores.sort(key=lambda x: x["difficulty"], reverse=True)
        return measure_scores[:top_n]

    def generate_practice_plan(
        self,
        file_path: str,
        difficulty_metrics: dict,
        score: music21.stream.Score | None = None,
        hardest: list[dict] | None = None,
    ) -> str:
        """
        Generate a multi-day practice plan based on the score's difficulty.
        Returns a formatted string.
        """
        total_measures = difficulty_metrics.get("total_measures", 0)
        overall = difficulty_metrics.get("overall", 5)

        if total_measures == 0:
            return "Could not generate a practice plan (no measures found)."

        # Determine how many measures per day based on difficulty
        if overall <= 3:
            measures_per_day = max(total_measures // 3, 4)
            est_days = max(total_measures // measures_per_day, 3)
            pace = "relaxed"
        elif overall <= 6:
            measures_per_day = max(total_measures // 5, 3)
            est_days = max(total_measures // measures_per_day, 5)
            pace = "moderate"
        else:
            measures_per_day = max(total_measures // 7, 2)
            est_days = max(total_measures // measures_per_day, 7)
            pace = "careful"

        # Get hardest measures for focused practice
        if hardest is None:
            hardest = self.get_hardest_measures(file_path, top_n=3, score=score)
        else:
            hardest = hardest[:3]
        hard_measures = [str(m["measure"]) for m in hardest]

        plan_lines = []
        plan_lines.append(f"**Estimated learning time:** {est_days} days ({pace} pace)")
        plan_lines.append(f"**Measures per session:** ~{measures_per_day}")
        plan_lines.append("")

        current = 1
        day = 1
        while current <= total_measures:
            end = min(current + measures_per_day - 1, total_measures)
            plan_lines.append(f"**Day {day}:** Measures {current}–{end}")
            current = end + 1
            day += 1

        if hard_measures:
            plan_lines.append("")
            plan_lines.append(f"**⚠️ Focus sessions:** Spend extra time on measures {', '.join(hard_measures)} (highest complexity)")

        # Add technique tips based on difficulty metrics
        plan_lines.append("")
        plan_lines.append("**💡 Technique Tips:**")
        if difficulty_metrics.get("hand_span", 0) >= 6:
            plan_lines.append("- Practice chord stretches slowly before playing at tempo")
        if difficulty_metrics.get("rhythmic_complexity", 0) >= 6:
            plan_lines.append("- Use a metronome, start at 50% tempo and build up gradually")
        if difficulty_metrics.get("chord_density", 0) >= 5:
            plan_lines.append("- Practice hands separately before combining")
        if difficulty_metrics.get("note_density", 0) >= 6:
            plan_lines.append("- Break fast passages into small groups of 4 notes")
        if overall <= 4:
            plan_lines.append("- This piece is great for sight-reading practice!")

        return "\n".join(plan_lines)
