import unittest

import numpy as np

from depthposekit.data import assign_groups
from depthposekit.metrics import average_precision, box_and_landmark_metrics


class GeometryMetricsTest(unittest.TestCase):
    def test_perfect_bbox_and_named_landmarks(self):
        pred = [{"box_xyxy": [10, 10, 110, 110], "score": 0.8, "keypoints_xy_confidence": [[45, 49, 0.9]]}]
        truth = [{"box": [10, 10, 110, 110], "points": [[45, 49]]}]
        for kind in ("bbox", "pose"):
            self.assertEqual(average_precision([(pred, truth)], kind, np.array([0.1]))["map50_95"], 1.0)

    def test_high_confidence_false_positive_reduces_ap(self):
        correct = {"box_xyxy": [10, 10, 110, 110], "score": 0.8}
        false = {"box_xyxy": [200, 200, 220, 220], "score": 0.9}
        truth = [{"box": [10, 10, 110, 110]}]
        self.assertEqual(average_precision([([false, correct], truth)], "bbox", None)["ap75"], 0.5)

    def test_all_invisible_pose_has_no_ap(self):
        self.assertIsNone(average_precision([([], [{"box": [0, 0, 25, 25], "points": [None]}])],
                                            "pose", np.array([0.1]))["map50_95"])

    def test_precision_recall_use_the_stated_confidence_cutoff(self):
        first = {"box_xyxy": [0, 0, 20, 20], "score": 0.8}
        second = {"box_xyxy": [25, 25, 45, 45], "score": 0.14}
        false = {"box_xyxy": [50, 50, 70, 70], "score": 0.15}
        truth = [{"box": [0, 0, 20, 20]}, {"box": [25, 25, 45, 45]}]
        scores = average_precision([([first, second, false], truth)], "bbox", None)
        self.assertEqual(scores["precision50"], 0.5)
        self.assertEqual(scores["recall50"], 0.5)
        self.assertGreater(scores["ap50"], 0.5)

    def test_localization_errors_use_only_matched_labeled_points(self):
        pred = {"box_xyxy": [1, 0, 21, 20], "score": 0.8, "keypoints_xy_confidence": [[8, 9, 1], [1, 1, 1]]}
        truth = {"box": [0, 0, 20, 20], "points": [[5, 5], None]}
        _, diagnostics = box_and_landmark_metrics([([pred], [truth]), ([], [truth])], ("nose", "tail"))
        self.assertEqual(diagnostics["boxes"]["mean_center_error_px"], 1.0)
        self.assertEqual(diagnostics["boxes"]["mean_edge_error_px"], 0.5)
        self.assertEqual(diagnostics["keypoints"][0]["mean_error_px"], 5.0)
        self.assertEqual(diagnostics["keypoints"][0]["matched"], 1)
        self.assertEqual(diagnostics["keypoints"][0]["labeled"], 2)
        self.assertIsNone(diagnostics["keypoints"][1]["mean_error_px"])

    def test_split_assigns_each_group_once(self):
        split = assign_groups(["a", "a", "b", "c"], 42)
        self.assertEqual(set(split), {"a", "b", "c"})
        self.assertEqual(set(split.values()), {"train", "val", "test"})
