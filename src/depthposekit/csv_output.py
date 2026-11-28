"""Write frame-aligned measurements as CSV during video inference."""

import csv
import gzip
from contextlib import ExitStack

import numpy as np


class CsvOutput:
    def __init__(self, folder, keypoints, *, dense=False):
        self.keypoints = keypoints
        self.files = {name: name + ".csv" for name in ("boxes", "keypoints", "depth")}
        self.stack = ExitStack()
        with ExitStack() as opening:
            def writer(name, fields):
                file = opening.enter_context((folder / self.files[name]).open("w", encoding="utf-8", newline=""))
                table = csv.writer(file)
                table.writerow(("frame", "timestamp_seconds", *fields))
                return table

            self.boxes = writer("boxes", ("detection_index", "class", "confidence", "x1_px", "y1_px", "x2_px", "y2_px"))
            self.points = writer("keypoints", ("detection_index", "landmark", "x_px", "y_px", "confidence", "depth_m"))
            self.depth = writer("depth", ("grid_width", "grid_height", "focal_length_px_at_grid_size", "valid_pixels",
                                         "min_depth_m", "median_depth_m", "max_depth_m"))
            self.grid = None
            self.grid_width = None
            if dense:
                self.files["depth_grid"] = "depth-grid.csv.gz"
                self.grid = opening.enter_context(gzip.open(folder / self.files["depth_grid"], "wt", encoding="utf-8",
                                                            newline="", compresslevel=1))
            self.stack = opening.pop_all()

    def add(self, index, timestamp, result):
        frame = (index, timestamp)
        depth = result.depth_m
        height, width = depth.shape
        source_height, source_width = result.geometry.original
        valid = depth[np.isfinite(depth) & (depth > 0)]
        stats = (float(valid.min()), float(np.median(valid)), float(valid.max())) if valid.size else (None, None, None)
        self.depth.writerow((*frame, width, height, result.focal_length_px_at_model_input, valid.size, *stats))
        for detection, item in enumerate(result.instances):
            self.boxes.writerow((*frame, detection, item["class"], item["score"], *item["box_xyxy"]))
            for name, (x, y, confidence) in zip(self.keypoints, item["keypoints_xy_confidence"]):
                value = None
                if 0 <= x < source_width and 0 <= y < source_height:
                    gx = min(width - 1, int((x + 0.5) * width / source_width))
                    gy = min(height - 1, int((y + 0.5) * height / source_height))
                    sampled = float(depth[gy, gx])
                    if np.isfinite(sampled) and sampled > 0:
                        value = sampled
                self.points.writerow((*frame, detection, name, x, y, confidence, value))
        if self.grid is not None:
            if self.grid_width is None:
                self.grid_width = width
                csv.writer(self.grid).writerow(("frame", "y", *(f"x_{x}" for x in range(width))))
            grid_rows = np.column_stack((np.full(height, index), np.arange(height), depth))
            np.savetxt(self.grid, grid_rows, delimiter=",", fmt=("%d", "%d", *("%.9g",) * width))

    def close(self):
        self.stack.close()
