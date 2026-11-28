import unittest
from types import SimpleNamespace

import numpy as np

from depthposekit.app import export_depth_range
from depthposekit.project import MOUSE
from depthposekit.video import overlays, palette, wide_depth_range


class DepthWindowTest(unittest.TestCase):
    def test_export_rejects_incomplete_and_invalid_limits(self):
        self.assertIsNone(export_depth_range({"depthNear": "", "depthFar": " "}))
        self.assertEqual(export_depth_range({"depthNear": " 2.8 ", "depthFar": "3.6"}), (2.8, 3.6))
        for near, far in [("3", ""), ("", "3"), ("two", "3"), ("-1", "3"), ("3", "2"), ("3", "3"), ("3", "inf")]:
            with self.subTest(near=near, far=far), self.assertRaises(ValueError):
                export_depth_range({"depthNear": near, "depthFar": far})

    def test_narrow_window_uses_more_of_palette_at_farther_depths(self):
        depth = np.tile(np.array([1.0, 2.5, 3.0, 3.5], dtype=np.float32), (2, 1))
        result = SimpleNamespace(depth_m=depth, instances=[])
        source = np.zeros((2, 4, 3), dtype=np.uint8)
        auto = overlays(source, result, palette("gray"), (1.0, 3.5), 4, ("depth",), MOUSE)["depth"]
        narrow = overlays(source, result, palette("gray"), (2.5, 3.5), 4, ("depth",), MOUSE)["depth"]
        self.assertEqual(int(narrow[0, 0, 0]), 0)
        self.assertGreater(int(narrow[0, 3, 0]) - int(narrow[0, 1, 0]), int(auto[0, 3, 0]) - int(auto[0, 1, 0]))
        np.testing.assert_array_equal(result.depth_m[0], [1.0, 2.5, 3.0, 3.5])

    def test_wider_playback_has_its_own_encoding_range(self):
        self.assertEqual(wide_depth_range((2.7, 3.8)), (2.0, 5.0))
        self.assertEqual(wide_depth_range((1.0, 6.2)), (1.0, 6.2))
        depth = np.tile(np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32), (2, 1))
        result = SimpleNamespace(depth_m=depth, instances=[])
        source = np.zeros((2, 4, 3), dtype=np.uint8)
        exports = overlays(source, result, palette("gray"), (3.0, 4.0), 4, ("depth", "interactive"), MOUSE,
                           preview_limits=(2.0, 5.0))
        np.testing.assert_array_equal(exports["depth"][0, :, 0], [0, 0, 255, 255])
        np.testing.assert_array_equal(exports["interactive"][0, 4:, 0], [0, 85, 170, 255])
