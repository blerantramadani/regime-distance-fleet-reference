"""Public smoke tests using invented residuals, one regime descriptor and alarm flags."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "revision_2026-12"))
from core import peer_states
from run_detect_2015 import episode_starts, persistent_rows


class PeerReferenceTest(unittest.TestCase):
    def score(self, target=0.0, size=5):
        names = list("ABCDE")[:size]
        frame = pd.DataFrame({
            "timestamp": pd.Timestamp("2000-01-01 12:00"),
            "turbine_id": names,
            "residual": [target, 1., 2., 3., 4.][:size],
            "regime_0": [0., 0., 2., 3., 4.][:size],
        })
        return peer_states(frame, dict.fromkeys(names, 1.0), 1.0, names)

    def test_reference_medians(self):
        # A's closest peer B carries more than half of the Gaussian weight.
        s = self.score()
        self.assertTrue(s["valid"][0, 0])
        self.assertEqual(s["count"][0, 0], 4)
        self.assertAlmostEqual(s["distance"][0, 0], -1.0)
        self.assertAlmostEqual(s["static_trim"][0, 0], -2.5)
        self.assertAlmostEqual(s["static_lower"][0, 0], -2.0)

    def test_target_shift_passes_through_leave_one_out(self):
        before = self.score()
        after = self.score(target=3.0)
        for key in ("distance", "static_trim", "static_lower"):
            self.assertAlmostEqual(after[key][0, 0] - before[key][0, 0], 3.0)

    def test_three_peers_required(self):
        self.assertFalse(self.score(size=3)["valid"][0, 0])
        self.assertTrue(self.score(size=4)["valid"][0, 0])


class AlarmTest(unittest.TestCase):
    def test_persistence_restarts_after_gap(self):
        flags = np.ones((8, 1), dtype=bool)
        # False indicates that the current row does not follow a contiguous row.
        contiguous = np.array([False, True, True, True, False, True, True, True])
        alarms = persistent_rows(flags, contiguous, 3)
        starts = episode_starts(alarms, contiguous)
        self.assertEqual(np.flatnonzero(alarms[:, 0]).tolist(), [2, 3, 6, 7])
        self.assertEqual(np.flatnonzero(starts[:, 0]).tolist(), [2, 6])

    def test_isolated_flags_do_not_trigger_alarm(self):
        flags = np.array([1, 1, 0, 1, 1], dtype=bool)[:, None]
        continuity = np.array([False, True, True, True, True])
        self.assertFalse(persistent_rows(flags, continuity, 3).any())


if __name__ == "__main__":
    unittest.main()
