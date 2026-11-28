"""Preview a video or export aligned geometry, depth, and H.264 views."""

import json
import math
from dataclasses import asdict
from fractions import Fraction
from tempfile import NamedTemporaryFile
from time import perf_counter
from pathlib import Path

import cv2
import numpy as np

from .csv_output import CsvOutput
from .data import video_paths
from .model import GeometryModel, WINDOW
from .project import write_json


MODES = ("pose", "depth", "combined")
BASE_PREVIEW_RANGE = (2.0, 5.0)
WIDE_PREVIEW_FILE = "interactive-wide.mp4"
WIDE_PREVIEW_METADATA = "preview-window.json"
PALETTES = {
    "turbo": cv2.COLORMAP_TURBO, "inferno": cv2.COLORMAP_INFERNO, "magma": cv2.COLORMAP_MAGMA,
    "viridis": cv2.COLORMAP_VIRIDIS, "cividis": cv2.COLORMAP_CIVIDIS, "plasma": cv2.COLORMAP_PLASMA,
    "gray": None, "bone": cv2.COLORMAP_BONE, "spectral": None, "coolwarm": None,
}
COLORS = ((44, 219, 253), (224, 195, 67), (228, 110, 253), (100, 240, 130),
          (80, 160, 255), (255, 191, 145), (245, 116, 118))


def palette(name):
    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    if name == "gray":
        return np.repeat(ramp, 3, axis=1)
    if name in ("spectral", "coolwarm"):
        from matplotlib import colormaps

        colors = colormaps["Spectral_r" if name == "spectral" else name](np.linspace(0, 1, 256), bytes=True)
        return np.ascontiguousarray(colors[:, :3][:, ::-1])
    return cv2.applyColorMap(ramp, PALETTES[name])[:, 0]


def depth_limits(depth):
    valid = depth[np.isfinite(depth) & (depth > 0)]
    if not valid.size:
        raise ValueError("This frame contains no finite positive depths.")
    near, far = map(float, np.percentile(valid, (0.5, 99.5)))
    return (max(0, near - 0.05), far + 0.05) if near == far else (near, far)


def valid_depth_range(limits):
    try:
        near, far = limits
        return 0 <= near < far < math.inf
    except (TypeError, ValueError):
        return False


def wide_depth_range(limits):
    return min(BASE_PREVIEW_RANGE[0], limits[0]), max(BASE_PREVIEW_RANGE[1], limits[1])


def depth_indices(depth, valid, limits):
    low, high = limits
    return (np.clip((np.where(valid, depth, low) - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def overlays(bgr, result, colors, limits, max_display, modes, project, *, preview_limits=None):
    h, w = bgr.shape[:2]
    gain = min(1, max_display / max(h, w))
    width, height = max(2, round(w * gain / 2) * 2), max(2, round(h * gain / 2) * 2)
    frame = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    interactive = "interactive" in modes
    images = {"pose": frame.copy()} if "pose" in modes or interactive else {}
    if "depth" in modes or "combined" in modes or interactive:
        depth = result.depth_m
        valid = np.isfinite(depth) & (depth > 0)
        indices = depth_indices(depth, valid, limits)
        if interactive:
            preview_indices = depth_indices(depth, valid, preview_limits) if preview_limits is not None else indices
            depth_index = cv2.resize(preview_indices, (width, height), interpolation=cv2.INTER_LINEAR)
        depth_color = colors[indices]
        depth_color[~valid] = 0
        depth_color = cv2.resize(depth_color, (width, height), interpolation=cv2.INTER_LINEAR)
        if "depth" in modes:
            images["depth"] = depth_color
        if "combined" in modes:
            images["combined"] = cv2.addWeighted(frame, 0.55, depth_color, 0.45, 0)
    for mode, image in images.items():
        if mode == "depth":
            continue
        for item in result.instances:
            scale = (width / w, height / h, width / w, height / h)
            x1, y1, x2, y2 = np.rint(np.asarray(item["box_xyxy"]) * scale).astype(int)
            cv2.rectangle(image, (x1, y1), (x2, y2), (240, 240, 240), 2, cv2.LINE_AA)
            points = {name: (round(x * width / w), round(y * height / h))
                      for name, (x, y, score) in zip(project.keypoints, item["keypoints_xy_confidence"]) if score >= 0.25}
            for a, b in project.skeleton:
                if a in points and b in points:
                    cv2.line(image, points[a], points[b], (186, 203, 219), 1, cv2.LINE_AA)
            for i, name in enumerate(project.keypoints):
                if name in points:
                    cv2.circle(image, points[name], 4, COLORS[i % len(COLORS)], -1, cv2.LINE_AA)
    if interactive:
        images["interactive"] = np.concatenate((images["pose"], cv2.cvtColor(depth_index, cv2.COLOR_GRAY2BGR)), axis=1)
        if "pose" not in modes:
            del images["pose"]
    return images


def open_video_writer(file, fps, image):
    import av

    container = av.open(str(file), "w", options={"movflags": "+faststart"})
    try:
        encoder = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        encoder.width, encoder.height = image.shape[1], image.shape[0]
        encoder.pix_fmt = "yuv420p"
        encoder.options = {"preset": "veryfast", "crf": "23"}
    except Exception:
        container.close()
        raise
    return container, encoder


class Archive:
    def __init__(self, folder, fps, metadata, *, dense_csv=False):
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "depth").mkdir()
        self.folder, self.fps, self.metadata = folder, fps, metadata
        self.writers = {}
        self.frames = 0
        self.csv = CsvOutput(folder, metadata["keypoint_names"], dense=dense_csv)
        self.log = (folder / "predictions.jsonl").open("w", encoding="utf-8", buffering=1)

    def add(self, index, result, images):
        import av

        for mode, image in images.items():
            if mode not in self.writers:
                self.writers[mode] = open_video_writer(self.folder / f"{mode}.mp4", self.fps, image)
            container, encoder = self.writers[mode]
            for packet in encoder.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                container.mux(packet)
        relative = f"depth/{index:09d}.npy"
        np.save(self.folder / relative, result.depth_m, allow_pickle=False)
        timestamp = index / self.fps
        self.csv.add(index, timestamp, result)
        self.metadata["focal_length_px"] = result.focal_length_px_at_model_input * result.geometry.original[1] / result.geometry.resized[1]
        self.log.write(json.dumps({"frame": index, "timestamp_seconds": timestamp,
                                  "geometry": asdict(result.geometry), "instances": result.instances,
                                  "focal_length_px_at_model_input": result.focal_length_px_at_model_input,
                                  "depth_file": relative}, separators=(",", ":"), allow_nan=False) + "\n")
        self.frames += 1

    def close(self, status):
        self.log.close()
        self.csv.close()
        for container, encoder in self.writers.values():
            try:
                for packet in encoder.encode():
                    container.mux(packet)
            finally:
                container.close()
        write_json(self.folder / "recording.json", {
            **self.metadata, "status": status, "fps": self.fps, "frames": self.frames,
            "videos": {mode: f"{mode}.mp4" for mode in self.writers},
            "predictions": "predictions.jsonl", "depth_units": "meters",
            "csv": self.csv.files,
        })


def widen_preview(folder):
    """Create a wider playback proxy from completed exports and saved depth arrays."""
    import av

    metadata = json.loads((folder / "recording.json").read_text(encoding="utf-8"))
    if not valid_depth_range(metadata.get("depth_range_m")) or not 0 < metadata["fps"] < math.inf:
        raise ValueError("The recording must contain a saved metric depth range and FPS.")
    limits = wide_depth_range(metadata["depth_range_m"])
    with NamedTemporaryFile(dir=folder, suffix=".mp4", delete=False) as handle:
        temp = Path(handle.name)
    capture = cv2.VideoCapture(str(folder / "pose.mp4"))
    try:
        with (folder / "predictions.jsonl").open(encoding="utf-8") as log:
            if not capture.isOpened():
                raise ValueError("A saved keypoints and boxes video is required.")
            count = 0
            writer = None
            try:
                for line in log:
                    row = json.loads(line)
                    index = int(row["frame"])
                    ok, pose = capture.read()
                    if not ok:
                        raise ValueError("The pose video ended before the saved depth frames.")
                    depth = np.load(folder / "depth" / f"{index:09d}.npy", allow_pickle=False)
                    gray = depth_indices(depth, np.isfinite(depth) & (depth > 0), limits)
                    gray = cv2.resize(gray, (pose.shape[1], pose.shape[0]), interpolation=cv2.INTER_LINEAR)
                    packed = np.concatenate((pose, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)), axis=1)
                    if writer is None:
                        writer = open_video_writer(temp, metadata["fps"], packed)
                    container, encoder = writer
                    for packet in encoder.encode(av.VideoFrame.from_ndarray(packed, format="bgr24")):
                        container.mux(packet)
                    count += 1
                if not count or count != metadata["frames"] or capture.read()[0]:
                    raise ValueError("The saved pose, depth, and recording frame counts must agree.")
                for packet in encoder.encode():
                    container.mux(packet)
            finally:
                if writer is not None:
                    writer[0].close()
        temp.replace(folder / WIDE_PREVIEW_FILE)
        write_json(folder / WIDE_PREVIEW_METADATA, {"range_m": limits})
    finally:
        capture.release()
        temp.unlink(missing_ok=True)


def process_video(args, model, source, out):
    cap = cv2.VideoCapture(str(source))
    title = "DepthPoseKit | 1 Pose  2 Depth  3 Combined  C Palette  Q Quit"
    archive = None
    opened = False
    count = 0
    state = "error"
    stream = model.stream(focal_px=args.focal_px, confidence=args.conf)
    mode, colormap = args.mode, args.colormap
    colors = {colormap: palette(colormap)}
    limits = args.depth_range
    preview_limits = None
    save_modes = {"all": MODES, "combined": ("combined",), "none": ()}[args.save_views] if out else ()
    if out and getattr(args, "interactive_preview", False):
        save_modes += ("interactive",)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < math.inf:
            raise ValueError(f"Could not read a video with known FPS: {source}")
        first = max(0, args.start_frame - WINDOW + 1)
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("Unable to seek to the requested frame.")
        index = first
        started = perf_counter()
        while not args.frames or index < args.start_frame + args.frames:
            frame_start = perf_counter()
            ok, bgr = cap.read()
            if not ok:
                break
            result = stream.step(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if index >= args.start_frame:
                count += 1
                if limits is None and (save_modes or args.display):
                    limits = depth_limits(result.depth_m[::4, ::4])
                if "interactive" in save_modes and preview_limits is None:
                    preview_limits = wide_depth_range(limits)
                saved = {}
                if save_modes:
                    modes = set(save_modes) | ({mode} if args.display and colormap == args.colormap else set())
                    saved = overlays(bgr, result, colors[args.colormap], limits, args.max_display, modes, model.project,
                                     preview_limits=preview_limits)
                if out:
                    if archive is None:
                        archive = Archive(out, fps, {"source": str(source.resolve()),
                                          "keypoint_names": model.project.keypoints, "window": WINDOW,
                                          "saved_colormap": args.colormap, "depth_range_m": limits,
                                          "preview_depth_range_m": preview_limits},
                                          dense_csv=getattr(args, "dense_depth_csv", False))
                    archive.add(index, result, {m: saved[m] for m in save_modes})
                if args.display:
                    if colormap not in colors:
                        colors[colormap] = palette(colormap)
                    image = saved.get(mode) if colormap == args.colormap else None
                    if image is None:
                        image = overlays(bgr, result, colors[colormap], limits, args.max_display, (mode,), model.project)[mode]
                    cv2.imshow(title, image)
                    opened = True
                    key = cv2.waitKey(max(1, round(1000 * (1 / fps - (perf_counter() - frame_start))))) & 255
                    if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        state = "stopped"
                        break
                    if ord("1") <= key <= ord("3"):
                        mode = MODES[key - ord("1")]
                    if key in (ord("c"), ord("C")):
                        names = tuple(PALETTES)
                        colormap = names[(names.index(colormap) + 1) % len(names)]
            index += 1
        if state != "stopped":
            state = "complete"
    except KeyboardInterrupt:
        state = "stopped"
    finally:
        cap.release()
        try:
            if archive is not None:
                archive.close(state)
        finally:
            if opened:
                cv2.destroyAllWindows()
    if not count:
        raise ValueError(f"No requested frames in {source}")
    print(json.dumps({"source": source.name, "frames": count, "elapsed_seconds": perf_counter() - started}), flush=True)


def preview(args):
    if min(args.start_frame, args.frames) < 0 or args.max_display < 64:
        raise ValueError("Invalid range or display size.")
    if args.depth_range is not None and not valid_depth_range(args.depth_range):
        raise ValueError("Depth display range needs two values with 0 ≤ near < far.")
    sources = video_paths(args.source)
    batch = args.source.is_dir()
    if not args.out and (batch or not args.display):
        raise ValueError("Choose an output directory for batch or headless use.")
    if batch and args.display:
        args.display = False
    if getattr(args, "model", None) is not None:
        model = GeometryModel.load_inference(args.model, device=args.device, long_side=args.long_side)
    else:
        model = GeometryModel.load(args.apple_weights, args.geometry, device=args.device,
                                   focal_weights=args.focal_weights, long_side=args.long_side)
    for index, source in enumerate(sources, 1):
        out = args.out / f"{index:03d}-{source.stem}" if batch else args.out
        process_video(args, model, source, out)
