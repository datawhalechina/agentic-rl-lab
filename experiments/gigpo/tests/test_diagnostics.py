"""Hand-calculated checks for batch-wide GiGPO diagnostic denominators."""

from __future__ import annotations

import unittest

from test_experiment import trajectory
from advantages import assign_advantages


DIAGNOSTIC_FIELDS = (
    "matched_nonzero_micro_fraction", "informative_anchor_fraction",
    "noninitial_nonzero_micro_fraction", "macro_abs_mean", "weighted_micro_abs_mean",
)


class DiagnosticTests(unittest.TestCase):
    def test_conditioned_fraction_from_100_steps(self):
        # Ten matched steps: eight with signal, two with equal returns.
        batch = []
        for group in range(5):
            batch.extend([
                trajectory(["same"], group=f"pair-{group}", branch=0),
                trajectory(["same"], group=f"pair-{group}", branch=1, won=group < 4),
            ])
        batch.extend(trajectory(["same"], group=f"singleton-{i}") for i in range(90))
        stats = assign_advantages(batch, algorithm="gigpo", step_weight=2)
        self.assertAlmostEqual(stats.matched_step_fraction, 0.1)
        self.assertAlmostEqual(stats.nonzero_micro_fraction, 0.08)
        self.assertAlmostEqual(stats.matched_nonzero_micro_fraction, 0.8)
        self.assertAlmostEqual(stats.informative_anchor_fraction, 0.8)
        self.assertEqual(stats.noninitial_nonzero_micro_fraction, 0)
        self.assertAlmostEqual(stats.macro_abs_mean, 0.04)
        self.assertAlmostEqual(stats.weighted_micro_abs_mean, 0.08)

    def test_anchor_fraction_weights_groups_equally(self):
        batch = [trajectory(["root"], group="equal", branch=i) for i in range(4)]
        batch.extend([
            trajectory(["root"], group="different", won=True),
            trajectory(["root"], group="different", branch=1),
            trajectory(["root"], group="singleton"),
        ])
        stats = assign_advantages(batch, algorithm="gigpo")
        self.assertAlmostEqual(stats.informative_anchor_fraction, 1 / 2)
        self.assertAlmostEqual(stats.matched_nonzero_micro_fraction, 2 / 6)

    def test_magnitudes_weight_steps_and_apply_step_weight(self):
        batch = [trajectory(["root"], won=True),
                 trajectory(["root", "b", "c"], branch=1),
                 trajectory(["root", "d"], branch=2)]
        stats = assign_advantages(batch, algorithm="gigpo", step_weight=0.25)
        # One step with macro 2/3, five steps with macro -1/3.
        self.assertAlmostEqual(stats.macro_abs_mean, 7 / 18)
        self.assertAlmostEqual(stats.micro_abs_mean, 2 / 9)
        self.assertAlmostEqual(stats.weighted_micro_abs_mean, 1 / 18)
        self.assertEqual(stats.noninitial_nonzero_micro_fraction, 0)

    def test_noninitial_signals_include_repeated_visits(self):
        batch = [trajectory(["start", "repeat", "repeat"], won=True),
                 trajectory(["other-start", "single"], group="other")]
        stats = assign_advantages(batch, algorithm="gigpo", gamma=0.5)
        self.assertEqual(stats.cross_trajectory_step_fraction, 0)
        self.assertEqual(stats.matched_nonzero_micro_fraction, 1)
        self.assertEqual(stats.informative_anchor_fraction, 1)
        self.assertAlmostEqual(stats.nonzero_micro_fraction, 2 / 5)
        self.assertAlmostEqual(stats.noninitial_nonzero_micro_fraction, 2 / 3)

    def test_grpo_and_zero_weight_separate_potential_from_applied_signal(self):
        for algorithm, weight in [("grpo", 1), ("gigpo", 0)]:
            with self.subTest(algorithm=algorithm):
                batch = [trajectory(["root", "a"], won=True),
                         trajectory(["root", "b", "c"], won=True, branch=1)]
                stats = assign_advantages(batch, algorithm=algorithm, gamma=0.5, step_weight=weight)
                self.assertEqual(stats.informative_anchor_fraction, 1)
                self.assertEqual(stats.matched_nonzero_micro_fraction, int(algorithm == "gigpo"))
                self.assertEqual(stats.noninitial_nonzero_micro_fraction, 0)
                self.assertEqual(stats.macro_abs_mean, 0)
                self.assertEqual(stats.weighted_micro_abs_mean, 0)

    def test_empty_no_match_and_equal_returns_have_zero_diagnostics(self):
        empty_trajectory = trajectory(["unused"])
        empty_trajectory.steps.clear()
        cases = [[], [empty_trajectory], [trajectory(["only"])],
                 [trajectory(["same"]), trajectory(["same"], branch=1)]]
        for batch in cases:
            with self.subTest(trajectories=len(batch)):
                stats = assign_advantages(batch, algorithm="gigpo")
                for field in DIAGNOSTIC_FIELDS:
                    self.assertEqual(getattr(stats, field), 0, field)

    def test_diagnostic_tolerance_ignores_tiny_return_differences(self):
        for delta, expected in [(1e-13, 0), (1e-11, 1)]:
            with self.subTest(delta=delta):
                batch = [trajectory(["root"]), trajectory(["root"], branch=1)]
                batch[1].reward = batch[1].steps[0].reward = delta
                stats = assign_advantages(batch, algorithm="gigpo")
                self.assertEqual(stats.informative_anchor_fraction, expected)
                self.assertEqual(stats.matched_nonzero_micro_fraction, expected)


if __name__ == "__main__":
    unittest.main()
