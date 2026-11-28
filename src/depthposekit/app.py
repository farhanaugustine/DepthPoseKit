"""Local browser UI and a single background job runner."""

import json
import math
import mimetypes
import re
import secrets
import subprocess
import sys
import threading
import webbrowser
from argparse import Namespace
from collections import deque
from contextlib import redirect_stdout
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from safetensors import SafetensorError

from .data import dataset_images, load_labels, prepare, read_image, save_labels, validate_instances
from .model import FORMAT, INFERENCE_FORMAT, checkpoint_format, inference_path, package_model
from .project import MOUSE, Project, write_json
from .train import fit
from .video import (MODES, PALETTES, WIDE_PREVIEW_FILE, WIDE_PREVIEW_METADATA, palette,
                    preview, valid_depth_range, wide_depth_range, widen_preview)


VIDEO_TABLES = ("boxes.csv", "keypoints.csv", "depth.csv", "depth-grid.csv.gz")
RESULT_FILES = {"pose.mp4", "depth.mp4", "combined.mp4", "losses.png", "bbox-ap.png", "pose-ap.png", "metrics.csv",
                "validation-diagnostics.json", "interactive.mp4", WIDE_PREVIEW_FILE, *VIDEO_TABLES}


class Job:
    def __init__(self):
        self.state = "idle"
        self.logs = deque(maxlen=80)
        self.kind, self.out, self.error = "", "", ""
        self.warning = ""
        self.progress = None
        self.epochs_completed = 0
        self.lock = threading.Lock()

    def write(self, value):
        if value.strip():
            with self.lock:
                self.logs.append(value.strip())

    def flush(self):
        pass

    def report_progress(self, **progress):
        with self.lock:
            self.progress = progress

    def report_epoch(self, epoch):
        with self.lock:
            self.epochs_completed = epoch

    def report_warning(self, warning):
        with self.lock:
            self.warning = warning

    def start(self, kind, out, function):
        with self.lock:
            if self.state == "running":
                raise ValueError("Wait for the active job to finish.")
            self.state, self.kind, self.out, self.error = "running", kind, str(out), ""
            self.warning = ""
            self.progress = None
            self.epochs_completed = 0
            self.logs.clear()

        def run():
            try:
                with redirect_stdout(self):
                    function()
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
                    self.state = "error"
            else:
                with self.lock:
                    self.state = "complete"

        threading.Thread(target=run, daemon=True).start()

    def snapshot(self):
        with self.lock:
            return {"state": self.state, "kind": self.kind, "out": self.out, "error": self.error,
                    "warning": self.warning, "logs": list(self.logs), "progress": self.progress,
                    "epochs_completed": self.epochs_completed}


def path(value, name="Path"):
    if not value or not value.strip():
        raise ValueError(f"{name} is required.")
    return Path(value.strip().strip('"')).expanduser().resolve()


def optional(value):
    return path(value) if value and value.strip() else None


def focal_inputs(body):
    value = body.get("focalPx")
    focal = optional(body.get("focalWeights"))
    if value and focal is not None:
        raise ValueError("Choose one focal length source.")
    return {"focal_weights": focal, "focal_px": float(value) if value else None}


def export_depth_range(body):
    fields = [str(body.get(key, "")).strip() for key in ("depthNear", "depthFar")]
    if not any(fields):
        return None
    message = "Enter both depth display limits in meters with 0 ≤ near < far, or leave both blank."
    try:
        limits = tuple(map(float, fields))
    except ValueError as error:
        raise ValueError(message) from error
    if not valid_depth_range(limits):
        raise ValueError(message)
    return limits


def recording_metadata(file):
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def recorded_focal_px(root, metadata):
    focal = metadata.get("focal_length_px")
    if isinstance(focal, (int, float)) and 0 < focal < math.inf:
        return focal
    try:
        with (root / "predictions.jsonl").open("rb") as log:
            size = log.seek(0, 2)
            log.seek(max(0, size - 65536))
            row = json.loads(log.read().splitlines()[-1])
        geometry = row["geometry"]
        focal = row["focal_length_px_at_model_input"] * geometry["original"][1] / geometry["resized"][1]
        return focal if 0 < focal < math.inf else None
    except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
        return None


def preview_recordings(folder):
    views = (*MODES, "interactive")

    def recording(root):
        available = [mode for mode in views if (root / f"{mode}.mp4").is_file()]
        if not available:
            return None
        tables = [name for name in VIDEO_TABLES if (root / name).is_file()]
        metadata = recording_metadata(root / "recording.json")
        display = metadata.get("depth_range_m")
        if not valid_depth_range(display):
            display = None
        playback = metadata.get("preview_depth_range_m")
        if not valid_depth_range(playback):
            playback = display
        interactive = "interactive.mp4" if "interactive" in available else None
        wide = recording_metadata(root / WIDE_PREVIEW_METADATA).get("range_m")
        if valid_depth_range(wide) and (root / WIDE_PREVIEW_FILE).is_file():
            playback, interactive = wide, WIDE_PREVIEW_FILE
            if "interactive" not in available:
                available.append("interactive")
        can_widen = (playback is not None and (interactive is None or tuple(playback) != wide_depth_range(playback))
                     and "pose" in available and (root / "predictions.jsonl").is_file() and (root / "depth").is_dir())
        return {"name": root.name, "directory": str(root), "views": available, "tables": tables,
                "depth_range_m": display, "preview_depth_range_m": playback, "interactive_file": interactive,
                "can_widen": can_widen, "focal_length_px": recorded_focal_px(root, metadata)}

    single = recording(folder)
    if single:
        return [single]
    return [item for child in sorted(folder.iterdir()) if child.is_dir() and (item := recording(child))]


def picker(kind):
    if kind not in ("directory", "video", "weights", "json"):
        raise ValueError("Unknown picker.")
    code = """
import sys, tkinter as tk
from tkinter import filedialog
root=tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
kind=sys.argv[1]
types={'video':[('Videos','*.mp4 *.mov *.avi *.mkv *.webm')], 'weights':[('Safetensors','*.safetensors')], 'json':[('JSON','*.json')]}
value=filedialog.askdirectory(title='Choose a local directory',parent=root) if kind=='directory' else filedialog.askopenfilename(title='Choose a local file',filetypes=types[kind],parent=root)
print(value)
root.destroy()
"""
    result = subprocess.run([sys.executable, "-c", code, kind], capture_output=True, text=True, timeout=180,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ValueError("The native file picker is unavailable. Enter a local path in the field.")
    return result.stdout.strip()


def start_job(job, body):
    kind = body["kind"]
    out = path(body.get("out"), "Output directory") if kind != "package" else None
    if kind == "extract":
        source = path(body.get("source"), "Video file or directory")
        count = int(body.get("count", 24))
        groups = optional(body.get("groupMap"))
        job.start(kind, out, lambda: print(json.dumps(prepare(source, out, count, 42, groups))))
    elif kind == "widen_preview":
        job.start(kind, out, lambda: widen_preview(out))
    elif kind == "train":
        dataset = path(body.get("data"), "Dataset directory")
        args = Namespace(project=path(body.get("project"), "Project JSON"), data=dataset, labels=dataset / "annotations.json",
                         apple_weights=path(body.get("appleWeights"), "Depth Pro 2-S weights"), out=out,
                         geometry=optional(body.get("geometry")), epochs=int(body.get("epochs", 12)),
                         lr=float(body.get("lr", 3e-4)), device=body.get("device") or "auto",
                         long_side=int(body.get("longSide", 640)), seed=42)
        def train_and_package():
            selected = fit(args, progress=job.report_progress, on_epoch=job.report_epoch)
            if body.get("focalWeights") or body.get("focalPx"):
                job.report_progress(phase="packaging", epoch=None, epochs=args.epochs, frames=None)
                try:
                    package_model(selected, args.apple_weights, inference_path(selected), **focal_inputs(body))
                except (OSError, ValueError, RuntimeError, SafetensorError) as error:
                    job.report_warning(f"Checkpoint saved. Could not package it for inference: {error}")

        job.start(kind, out, train_and_package)
    elif kind in ("package", "preview"):
        checkpoint = path(body.get("inferenceModel") or body.get("geometry"), "Model checkpoint")
        format_name = checkpoint_format(checkpoint)
        if kind == "package":
            if format_name != FORMAT:
                raise ValueError("Choose a trained geometry checkpoint to package.")
            out = inference_path(checkpoint)
            apple = path(body.get("appleWeights"), "Depth Pro 2-S weights")
            job.start(kind, out, lambda: package_model(checkpoint, apple, out, **focal_inputs(body)))
            return job.snapshot()
        source = path(body.get("source"), "Video file or directory")
        if bool(body.get("batch")) != source.is_dir():
            raise ValueError("Choose one video in preview mode or a directory in folder-export mode.")
        if format_name == INFERENCE_FORMAT:
            optics = {"model": checkpoint, "focal_px": None}
        elif format_name == FORMAT:
            if not body.get("appleWeights") or not (body.get("focalWeights") or body.get("focalPx")):
                raise ValueError("Choose a packaged inference model, or configure the separate depth weights in Model setup.")
            optics = {"geometry": checkpoint, "apple_weights": path(body["appleWeights"]), **focal_inputs(body)}
        else:
            raise ValueError("Choose a DepthPoseKit model checkpoint.")
        args = Namespace(source=source, out=out, **optics,
                         device=body.get("device") or "auto", long_side=None, start_frame=int(body.get("start", 0)),
                         frames=int(body.get("frames", 0)), display=False, mode="combined",
                         colormap=body.get("palette", "turbo"), depth_range=export_depth_range(body), save_views="all",
                         max_display=960, conf=0.15, interactive_preview=True, dense_depth_csv=bool(body.get("denseDepthCsv")))
        job.start(kind, out, lambda: preview(args))
    else:
        raise ValueError("Unknown job.")
    return job.snapshot()


def serve(port, open_browser=True, initial_project=None, initial_data=None):
    web = Path(__file__).with_name("web")
    if not (web / "index.html").is_file():
        raise FileNotFoundError("Build the browser app using the README instructions.")
    token = secrets.token_urlsafe(24)
    job = Job()
    labels_lock = threading.Lock()

    @lru_cache(maxsize=2)
    def manifest_index(root, _modified, _size):
        return dataset_images(root)

    def image_index(root):
        try:
            stamp = (root / "manifest.json").stat()
        except FileNotFoundError:
            return dataset_images(root)
        return manifest_index(root, stamp.st_mtime_ns, stamp.st_size)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def local(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.local():
                self.send_error(403)
                return
            route = urlsplit(self.path)
            query = {key: vals[0] for key, vals in parse_qs(route.query).items()}
            try:
                if route.path == "/api/bootstrap":
                    self.json({"token": token, "template": json.loads(MOUSE.metadata()),
                               "project": str(initial_project or ""), "data": str(initial_data or ""),
                               "project_settings": True, "single_file_inference": True, "depth_window": True,
                               "precise_depth_window": True})
                elif route.path == "/api/job":
                    self.json(job.snapshot())
                elif route.path == "/api/project":
                    project_file = path(query.get("project"))
                    raw = json.loads(project_file.read_text(encoding="utf-8-sig"))
                    payload = json.loads(Project.from_dict(raw).metadata())
                    if isinstance(raw.get("settings"), dict):
                        payload["settings"] = raw["settings"]
                    self.json(payload)
                elif route.path in ("/api/dataset", "/api/image", "/api/annotation"):
                    dataset = path(query.get("data"))
                    images = image_index(dataset)
                    if route.path == "/api/image":
                        self.file(images[query["image"]][0])
                        return
                    config = Project.read(path(query.get("project")))
                    annotations = load_labels(dataset / "annotations.json", config)
                    if route.path == "/api/dataset":
                        self.json([{"name": name, "split": split, "saved": name in annotations}
                                   for name, (_, split) in images.items()])
                    else:
                        name = query["image"]
                        self.json(annotations.get(name, {"instances": []}))
                elif route.path == "/api/results":
                    folder = path(query.get("out"))
                    if not folder.is_dir():
                        raise FileNotFoundError(folder)
                    test = folder / "test.json"
                    diagnostics = folder / "validation-diagnostics.json"
                    metrics = folder / "metrics.jsonl"
                    test_report = json.loads(test.read_text(encoding="utf-8")) if test.is_file() else None
                    selected = (test_report or {}).get("checkpoint")
                    package = inference_path(folder / selected) if selected and Path(selected).name == selected else None
                    self.json({"files": sorted(name for name in RESULT_FILES if (folder / name).is_file()),
                               "test": test_report,
                               "inference_model": str(package) if package is not None and package.is_file() else None,
                               "validation_diagnostics": json.loads(diagnostics.read_text(encoding="utf-8"))
                               if diagnostics.is_file() else None,
                               "epochs": [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
                               if metrics.is_file() else []})
                elif route.path == "/api/recordings":
                    self.json(preview_recordings(path(query.get("out"), "Inference output directory")))
                elif route.path == "/api/palettes":
                    self.json({name: palette(name)[:, ::-1].ravel().tolist() for name in PALETTES})
                elif route.path == "/api/media":
                    name = query["file"]
                    if name not in RESULT_FILES:
                        self.send_error(404)
                    else:
                        self.file(path(query.get("out")) / name)
                else:
                    asset = (web / route.path.lstrip("/")).resolve() if route.path != "/" else web / "index.html"
                    if not asset.is_relative_to(web.resolve()) or not asset.is_file():
                        self.send_error(404)
                    else:
                        self.file(asset)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.json({"error": str(exc)}, 400)

        def do_POST(self):
            if not self.local() or self.headers.get("X-Local-Token") != token:
                self.send_error(403)
                return
            try:
                count = int(self.headers.get("Content-Length", 0))
                if not 0 < count < 1024**2:
                    raise ValueError("Invalid request size.")
                body = json.loads(self.rfile.read(count))
                if self.path == "/api/pick":
                    self.json({"path": picker(body["kind"])})
                elif self.path == "/api/project":
                    config = Project.from_dict(body["value"])
                    dest = path(body.get("project"), "Project JSON")
                    payload = json.loads(config.metadata())
                    if "settings" in body:
                        if not isinstance(body["settings"], dict):
                            raise ValueError("Project settings must be a JSON object.")
                        payload["settings"] = body["settings"]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    write_json(dest, payload)
                    self.json({"saved": str(dest)})
                elif self.path == "/api/annotation":
                    root = path(body.get("data"), "Dataset directory")
                    config = Project.read(path(body.get("project"), "Project JSON"))
                    name = body["image"]
                    with labels_lock:
                        file, _ = image_index(root)[name]
                        height, width = read_image(file).shape[:2]
                        validate_instances(body["instances"], config, width, height)
                        dest = root / "annotations.json"
                        annotations = load_labels(dest, config)
                        annotations[name] = {"size": [width, height], "instances": body["instances"]}
                        save_labels(dest, config, annotations)
                    self.json({"saved": name})
                elif self.path == "/api/job":
                    self.json(start_job(job, body))
                else:
                    self.send_error(404)
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                self.json({"error": str(exc)}, 400)

        def json(self, value, status=200):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def file(self, file):
            with file.open("rb") as stream:
                size = file.stat().st_size
                start, end = 0, size - 1
                request_range = self.headers.get("Range")
                if request_range:
                    match = re.fullmatch(r"bytes=(\d+)-(\d*)", request_range)
                    if not match or int(match[1]) >= size:
                        self.send_error(416)
                        return
                    start = int(match[1])
                    end = min(end, int(match[2])) if match[2] else end
                    if end < start:
                        self.send_error(416)
                        return
                self.send_response(206 if request_range else 200)
                self.send_header("Content-Type", mimetypes.guess_type(file.name)[0] or "application/octet-stream")
                if file.name in VIDEO_TABLES:
                    self.send_header("Content-Disposition", f'attachment; filename="{file.name}"')
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("Accept-Ranges", "bytes")
                if request_range:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                stream.seek(start)
                left = end - start + 1
                try:
                    while left:
                        data = stream.read(min(256 * 1024, left))
                        if not data:
                            break
                        self.wfile.write(data)
                        left -= len(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"DepthPoseKit at {url} (Ctrl+C to stop)", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
