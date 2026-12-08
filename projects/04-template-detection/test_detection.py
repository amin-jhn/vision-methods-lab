"""Targeted regressions for transformed geometry, masks, and suppression."""

import unittest

import cv2
import numpy as np

from detect import Detection, search, suppress_overlaps, transform_template, weighted_correlation


class TemplateDetectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.template = rng.integers(30, 200, (23, 19, 3), dtype=np.uint8)

    def test_expanded_canvas_and_mask(self):
        transformed, mask = transform_template(self.template, 45, 1.5)
        self.assertGreater(transformed.shape[0], self.template.shape[0])
        self.assertGreater(transformed.shape[1], self.template.shape[1])
        self.assertEqual(transformed.shape, mask.shape)
        self.assertLess(float(mask[0, 0]), 0.1)

    def test_right_angle_has_exact_swapped_dimensions(self):
        transformed, _ = transform_template(self.template, 90, 1)
        self.assertEqual(transformed.shape, (self.template.shape[1], self.template.shape[0]))

    def test_mask_excludes_padding(self):
        template, mask = transform_template(self.template, 45, 1.5)
        scene = template.copy()
        scene[mask == 0] = 255
        response = weighted_correlation(scene, template, mask)
        self.assertAlmostEqual(float(response[0, 0]), 1, places=4)

    def test_coarse_refinement_recovers_known_transform(self):
        template, mask = transform_template(self.template, 45, 1.5)
        rng = np.random.default_rng(7)
        scene = rng.integers(30, 200, (150, 180), dtype=np.uint8)
        x, y = 61, 43
        region = scene[y:y + template.shape[0], x:x + template.shape[1]]
        region[:] = np.rint(template * mask + region * (1 - mask)).astype(np.uint8)
        scene = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
        for downsample in (1, 0.5):
            found = search(scene, self.template, [45], [1.5], threshold=0.8, downsample=downsample)
            self.assertTrue(found)
            self.assertEqual((found[0].x, found[0].y), (x, y))

    def test_suppression_prefers_score(self):
        lower = Detection(0, 0, 30, 30, 0.6, 0, 1)
        higher = Detection(1, 1, 30, 30, 0.9, 0, 1)
        other = Detection(90, 90, 30, 30, 0.7, 0, 1)
        self.assertEqual(suppress_overlaps([lower, other, higher]), [higher, other])

    def test_constant_template_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "Constant templates"):
            weighted_correlation(np.zeros((30, 30)), np.ones((5, 5)), np.ones((5, 5)))


if __name__ == "__main__":
    unittest.main()
