"""Focused regressions for track continuity and featureless input."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from track_features import (
    METHODS, benchmark, detect, detector, geometric_inliers, match_descriptors,
    propagate_tracks,
)


class TrackingRegressions(unittest.TestCase):
    def test_five_consecutive_observations(self):
        ids = np.empty(0, dtype=np.int64)
        lengths = np.empty(0, dtype=np.int64)
        next_id = 0
        for frame in range(5):
            matches = [] if frame == 0 else [cv2.DMatch(0, 0, 0)]
            ids, lengths, next_id = propagate_tracks(ids, lengths, matches, 1, next_id)
            self.assertEqual(int(lengths[0]), frame + 1)
        self.assertEqual(int(ids[0]), 0)
        self.assertTrue(lengths[0] >= 5)

    def test_gap_starts_a_new_identity(self):
        ids, lengths, next_id = propagate_tracks(
            np.array([4]), np.array([4]), [], 0, 5,
        )
        ids, lengths, _ = propagate_tracks(ids, lengths, [], 1, next_id)
        self.assertEqual(int(ids[0]), 5)
        self.assertEqual(int(lengths[0]), 1)

    def test_absent_or_single_descriptors(self):
        self.assertEqual(match_descriptors(None, None, "SIFT", "improved"), [])
        one = np.zeros((1, 32), dtype=np.uint8)
        self.assertEqual(match_descriptors(one, one, "ORB", "improved"), [])
        self.assertEqual(geometric_inliers([], [], []), [])

    def test_blank_frames(self):
        blank = np.zeros((128, 128), dtype=np.uint8)
        for profile in ("baseline", "improved"):
            for method in METHODS:
                with self.subTest(profile=profile, method=method):
                    points, descriptors = detect(blank, method, profile, detector(method, profile))
                    self.assertEqual(len(points), 0)
                    self.assertTrue(descriptors is None or descriptors.size == 0)

    def test_single_frame_sequence_has_no_stable_tracks(self):
        with tempfile.TemporaryDirectory() as folder:
            image = np.zeros((128, 128), dtype=np.uint8)
            path = Path(folder) / "000000.png"
            cv2.imencode(".png", image)[1].tofile(path)
            for method in METHODS:
                summary, rows, preview = benchmark([path], method, "improved", 5)
                self.assertEqual(summary["stable_tracks"], 0)
                self.assertEqual(summary["mean_accepted_matches"], 0)
                self.assertEqual(len(rows), 1)
                self.assertIsNone(preview)

    def test_geometry_rejects_injected_correspondence_errors(self):
        rng = np.random.default_rng(42)
        xyz = np.column_stack((rng.uniform(-1, 1, 50), rng.uniform(-1, 1, 50),
                               rng.uniform(4, 8, 50)))
        first = xyz[:, :2] / xyz[:, 2, None] * 400 + np.array([320, 240])
        xyz[:, 0] -= 0.5
        second = xyz[:, :2] / xyz[:, 2, None] * 400 + np.array([320, 240])
        second[:10] = rng.uniform([0, 0], [640, 480], size=(10, 2))
        points1 = [cv2.KeyPoint(float(x), float(y), 5) for x, y in first]
        points2 = [cv2.KeyPoint(float(x), float(y), 5) for x, y in second]
        cv2.setRNGSeed(2026)
        accepted = geometric_inliers(points1, points2,
                                     [cv2.DMatch(i, i, 0) for i in range(50)])
        self.assertGreaterEqual(len(accepted), 32)
        self.assertLessEqual(sum(match.queryIdx < 10 for match in accepted), 1)


if __name__ == "__main__":
    unittest.main()
