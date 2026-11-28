import csv
import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from depthposekit.csv_output import CsvOutput


class CsvOutputTest(unittest.TestCase):
    def test_tables_align_to_the_source_frame_and_dense_values_round_trip(self):
        depth = np.array([[0.123456789, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float32)
        frame = SimpleNamespace(
            depth_m=depth, geometry=SimpleNamespace(original=(4, 6)), focal_length_px_at_model_input=10.0,
            instances=[{"class": "mouse", "box_xyxy": [0, 0, 6, 4], "score": 0.9,
                        "keypoints_xy_confidence": [[2, 2, 0.7], [6, 4, 0.2]]}],
        )
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            output = CsvOutput(folder, ("nose", "tail_base"), dense=True)
            try:
                output.add(40, 2.0, frame)
            finally:
                output.close()
            with (folder / "boxes.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual(next(csv.DictReader(stream))["frame"], "40")
            with (folder / "keypoints.csv").open(newline="", encoding="utf-8") as stream:
                nose, tail = csv.DictReader(stream)
                self.assertEqual((nose["detection_index"], nose["landmark"], nose["depth_m"]), ("0", "nose", "4.0"))
                self.assertEqual(tail["depth_m"], "")
            with (folder / "depth.csv").open(newline="", encoding="utf-8") as stream:
                row = next(csv.DictReader(stream))
                self.assertEqual((row["grid_width"], row["grid_height"], row["valid_pixels"]), ("3", "2", "6"))
            with gzip.open(folder / "depth-grid.csv.gz", "rt", encoding="utf-8") as stream:
                decoded = np.loadtxt(stream, skiprows=1, delimiter=",", dtype=np.float32)
                np.testing.assert_array_equal(decoded[:, 2:], depth)
