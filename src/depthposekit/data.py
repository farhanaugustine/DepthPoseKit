"""Sample video frames and store portable, per-image geometry annotations."""

import json
import math
import random
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from .project import Project, write_json


VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def video_paths(source, *, recursive=False):
    source = Path(source)
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(source)
    paths = source.rglob("*") if recursive else source.iterdir()
    result = sorted(path for path in paths if path.is_file() and path.suffix.lower() in VIDEOS)
    if not result:
        raise ValueError(f"No video files in {source}")
    return result


def assign_groups(groups, seed):
    group_ids = sorted(set(groups))
    if not group_ids:
        raise ValueError("Add at least one source recording.")
    random.Random(seed).shuffle(group_ids)
    total = len(group_ids)
    test = max(1, round(0.15 * total)) if total >= 3 else 0
    val = max(1, round(0.15 * total)) if total >= 2 else 0
    return {name: "test" if i < test else "val" if i < test + val else "train"
            for i, name in enumerate(group_ids)}


def read_image(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def prepare(source, out, per_video, seed, group_map=None):
    """Split by source group before sampling evenly spaced frames."""
    if per_video < 1:
        raise ValueError("Choose at least one frame per recording.")
    paths = video_paths(source, recursive=True)
    base = source if source.is_dir() else source.parent
    keys = [path.relative_to(base).as_posix() for path in paths]
    group_map = json.loads(group_map.read_text(encoding="utf-8-sig")) if group_map else {}
    groups = [group_map.get(key, key) for key in keys]
    if any(not isinstance(group, str) or not group.strip() for group in groups):
        raise ValueError("Group IDs must be nonempty strings.")
    assignment = assign_groups(groups, seed)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, (path, key, group) in enumerate(zip(paths, keys, groups), 1):
        split = assignment[group]
        folder = out / "images" / split
        folder.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(path))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or total < 1 or not 0 < fps < math.inf:
                raise ValueError(f"Cannot determine video length and FPS: {path}")
            count = min(per_video, total)
            targets = ((np.arange(count) + 0.5) * total / count).astype(int)
            for frame in targets.tolist():
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                    raise OSError(f"Could not seek to frame {frame}: {path}")
                ok, image = cap.read()
                if not ok:
                    raise OSError(f"Could not read frame {frame}: {path}")
                image_path = folder / f"{index:04d}_{frame:08d}.jpg"
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise OSError(f"Could not encode {image_path}")
                image_path.write_bytes(encoded.tobytes())
                rows.append({"image": image_path.relative_to(out).as_posix(), "split": split, "source": key,
                             "group": group, "frame": frame, "timestamp_seconds": frame / fps})
        finally:
            cap.release()
        print(f"{split} {key}: {count} frames", flush=True)
    write_json(out / "manifest.json", {"version": 1, "seed": seed, "videos_root": str(base.resolve()), "images": rows})
    return {split: sum(row["split"] == split for row in rows) for split in SPLITS}


def safe_image(root, relative):
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Invalid relative image path: {relative}")
    path = root.joinpath(*parts.parts).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in IMAGES:
        raise ValueError(f"Invalid image path: {relative}")
    return path


def dataset_images(root):
    manifest = root / "manifest.json"
    if manifest.is_file():
        payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
        entries = payload["images"]
        image_root = (root / payload.get("images_root", ".")).resolve(strict=True)
    else:
        if not root.is_dir():
            raise FileNotFoundError(root)
        image_root = root.resolve(strict=True)
        entries = []
        for file in sorted(root.rglob("*")):
            if file.is_file() and file.suffix.lower() in IMAGES:
                relative = file.relative_to(root)
                split = relative.parts[0] if relative.parts[0] in SPLITS else "train"
                entries.append({"image": relative.as_posix(), "split": split})
    groups = {}
    result = {}
    for row in entries:
        name, split = row["image"], row["split"]
        group = row.get("group", row.get("source", name))
        if split not in SPLITS or name in result or groups.setdefault(group, split) != split:
            raise ValueError(f"Duplicate image or group split leakage: {name}")
        result[name] = (safe_image(image_root, name), split)
    if not result:
        raise ValueError(f"No images found in {root}")
    return result


def validate_instances(instances, project, w, h):
    if len(instances) > project.max_instances:
        raise ValueError(f"Maximum animals per image is {project.max_instances}.")
    for item in instances:
        x1, y1, x2, y2 = item["box"]
        if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
            raise ValueError("Draw the bounding box inside the image.")
        points = item["points"]
        if len(points) != len(project.keypoints):
            raise ValueError("Each animal needs one point or skip for every named landmark.")
        for point in points:
            if point is not None:
                x, y = point
                if not 0 <= x < w or not 0 <= y < h:
                    raise ValueError("Landmarks must be inside the image.")


def load_labels(path, project):
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if payload["version"] != 1 or Project.from_dict(payload["project"]) != project:
            raise ValueError("The annotation file uses a different project schema.")
        return payload["images"]
    return {}


def save_labels(path, project, annotations):
    write_json(path, {"version": 1, "project": asdict(project), "images": annotations})
