"""One frozen Apple encoder and depth decoder with trainable geometry heads."""

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .geometry import FrameGeometry, ProposalHead, decode_boxes
from .project import Project
from .refiner import Refiner


WINDOW = 5
FORMAT = "depthposekit-geometry-v1"
INFERENCE_FORMAT = "depthposekit-inference-v1"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_device(value):
    return torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if value == "auto" else value)


def _apple_state(weights, focal_weights=None):
    state = load_file(str(weights))
    if focal_weights is not None:
        if any(name.startswith("fov.") for name in state):
            raise ValueError("The Apple weights already contain a focal estimator.")
        state.update({f"fov.{name}": value for name, value in load_file(str(focal_weights)).items()})
    return state


def _build_apple(state, device):
    from depth_pro_2 import PRESETS, DepthPro2

    precision = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    has_focal = any(name.startswith("fov.") for name in state)
    preset = PRESETS["depthpro2-s"]
    with torch.device(device):
        apple = DepthPro2(backbone_preset=preset.backbone_preset, reassembled_blocks=preset.reassembled_blocks,
                          cross_frame_blocks=preset.cross_frame_blocks, dims_reassemble=preset.dims_reassemble,
                          dim_decoder=preset.dim_decoder, fov=has_focal, precision=precision)
    apple.load_state_dict(state, strict=True)
    return apple.eval().requires_grad_(False)


def load_apple(weights, device, focal_weights=None):
    return _build_apple(_apple_state(weights, focal_weights), device)


@torch.no_grad()
def frozen_features(apple, frame, cache=None, *, depth=False):
    from depth_pro_2.model import INPUT_MULTIPLE
    from depth_pro_2.network.encoder import autocast_for

    h, w = frame.shape[-2:]
    pad = (0, -w % INPUT_MULTIPLE, 0, -h % INPUT_MULTIPLE)
    batch = F.pad(frame[None], pad, mode="replicate") if any(pad) else frame[None]
    with autocast_for(frame.device, apple.precision)():
        tokens, grid = apple.encoder.encode(batch, cache)
        pyramid = apple.encoder.reassemble_tokens(tokens, grid)
        decoded = apple.decoder(pyramid) if depth else None
    inverse = apple.head(decoded.float())[:, 0, :h, :w] if depth else None
    return pyramid, inverse


class GeometryHeads(nn.Module):
    def __init__(self, project):
        super().__init__()
        self.project = project
        self.detector = ProposalHead(len(project.keypoints))
        self.refiner = Refiner(len(project.keypoints))

    def predict(self, frame, pyramid, extent, confidence):
        pose = self.detector(pyramid)[0]
        extent = pose.new_tensor(extent)
        boxes, scores = decode_boxes(pose, extent, confidence, self.project.max_instances)
        boxes, joints = self.refiner.frame(frame, boxes, extent)
        return boxes, joints, scores


def read_checkpoint(path):
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        metadata = archive.metadata() or {}
        if metadata.get("format") != FORMAT:
            raise ValueError(f"Unsupported geometry checkpoint: {path}")
        project = Project.from_dict(json.loads(metadata["project"]))
        weights = {key: archive.get_tensor(key) for key in archive.keys()}
    return project, weights, metadata


def checkpoint_format(path):
    try:
        with safe_open(str(path), framework="pt", device="cpu") as archive:
            return (archive.metadata() or {}).get("format")
    except SafetensorError as error:
        raise ValueError(f"Could not read the model checkpoint at {path}.") from error


def inference_path(checkpoint):
    return checkpoint.with_name(f"{checkpoint.stem}-inference.safetensors")


def package_model(checkpoint, apple_weights, out, *, focal_weights=None, focal_px=None):
    if out.exists():
        raise FileExistsError(f"An inference model already exists at {out}.")
    if focal_px is not None:
        if focal_weights is not None or not 0 < focal_px < math.inf:
            raise ValueError("Use either focal estimator weights or a positive calibrated focal length.")
    _, geometry, metadata = read_checkpoint(checkpoint)
    if metadata["apple_sha256"] != sha256(apple_weights):
        raise ValueError("The geometry heads require the same Apple S weights used for training.")
    apple = _apple_state(apple_weights, focal_weights)
    if focal_px is None and not any(name.startswith("fov.") for name in apple):
        raise ValueError("Add the focal estimator weights or enter a calibrated focal length.")
    tensors = {f"apple.{key}": value for key, value in apple.items()}
    tensors.update({f"geometry.{key}": value for key, value in geometry.items()})
    metadata = {**metadata, "format": INFERENCE_FORMAT}
    if focal_px is not None:
        metadata["focal_px"] = str(focal_px)
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        save_file(tensors, str(temp), metadata=metadata)
        if os.name == "nt":
            temp.rename(out)
        else:
            os.link(temp, out)
    finally:
        temp.unlink(missing_ok=True)


def write_checkpoint(path, heads, apple_hash, long_side, **metadata):
    tensors = {key: value.detach().cpu().contiguous() for key, value in heads.state_dict().items()}
    save_file(tensors, str(path), metadata={
        **{key: str(value) for key, value in metadata.items()},
        "format": FORMAT, "project": heads.project.metadata(),
        "apple_sha256": apple_hash, "long_side": str(long_side),
    })


def initialize_heads(project, weights, source_project):
    heads = GeometryHeads(project)
    if project.keypoints == source_project.keypoints:
        heads.load_state_dict(weights, strict=True)
        return heads
    current = heads.state_dict()
    for name in current:
        if name.startswith(("detector.pose.2.", "refiner.heatmap.")):
            continue
        current[name] = weights[name]
    for suffix in ("weight", "bias"):
        coarse, heatmap = f"detector.pose.2.{suffix}", f"refiner.heatmap.{suffix}"
        current[coarse][:5].copy_(weights[coarse][:5])
        for i, point in enumerate(project.keypoints):
            if point in source_project.keypoints:
                j = source_project.keypoints.index(point)
                current[coarse][5 + 3 * i:8 + 3 * i].copy_(weights[coarse][5 + 3 * j:8 + 3 * j])
                current[heatmap][i].copy_(weights[heatmap][j])
    heads.load_state_dict(current, strict=True)
    return heads


@dataclass(frozen=True)
class FramePrediction:
    depth_m: np.ndarray
    instances: list[dict]
    geometry: FrameGeometry
    focal_length_px_at_model_input: float


def instances_in_pixels(boxes, joints, scores, geometry, animal):
    scale = boxes.new_tensor(geometry.normalized_to_pixels)
    joints = torch.cat((joints[..., :2] * scale, joints[..., 2:]), dim=-1)
    return [{"box_xyxy": box, "keypoints_xy_confidence": points, "class": animal, "score": score}
            for box, points, score in zip((boxes * scale.repeat(2)).tolist(), joints.tolist(), scores.tolist())]


class GeometryModel:
    """Load the frozen weights once and open a fresh stream for each recording."""

    def __init__(self, apple, heads, device, long_side, focal_px=None):
        self.apple, self.heads, self.device, self.long_side = apple, heads, device, long_side
        self.default_focal_px = focal_px
        self.project = heads.project

    @classmethod
    def load(cls, apple_weights, geometry_weights, *, device="auto", focal_weights=None, long_side=None):
        project, weights, metadata = read_checkpoint(geometry_weights)
        if metadata["apple_sha256"] != sha256(apple_weights):
            raise ValueError("These geometry weights require the same Apple S checkpoint used for training.")
        return cls._from_weights(_apple_state(apple_weights, focal_weights), project, weights, metadata, device, long_side)

    @classmethod
    def load_inference(cls, checkpoint, *, device="auto", long_side=None):
        with safe_open(str(checkpoint), framework="pt", device="cpu") as archive:
            metadata = archive.metadata() or {}
            if metadata.get("format") != INFERENCE_FORMAT:
                raise ValueError("Choose a single-file inference model or package your trained geometry heads first.")
            project = Project.from_dict(json.loads(metadata["project"]))
            apple, geometry = {}, {}
            for key in archive.keys():
                section, _, name = key.partition(".")
                {"apple": apple, "geometry": geometry}[section][name] = archive.get_tensor(key)
        focal_px = float(metadata["focal_px"]) if "focal_px" in metadata else None
        return cls._from_weights(apple, project, geometry, metadata, device, long_side, focal_px)

    @classmethod
    def _from_weights(cls, apple, project, weights, metadata, device, long_side, focal_px=None):
        device = resolve_device(device)
        if device.type == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        size = int(metadata["long_side"]) if long_side is None else long_side
        if size < 0:
            raise ValueError("Long side must be nonnegative.")
        heads = GeometryHeads(project)
        heads.load_state_dict(weights, strict=True)
        return cls(_build_apple(apple, device), heads.to(device).eval(), device, size, focal_px)

    def stream(self, *, focal_px=None, confidence=0.15):
        if focal_px is None:
            focal_px = self.default_focal_px
        if focal_px is not None and not 0 < focal_px < math.inf:
            raise ValueError("Focal length must be positive and finite.")
        if focal_px is None and self.apple.fov is None:
            raise ValueError("Supply the focal estimator weights or a calibrated focal length in source pixels.")
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be in [0, 1].")
        return GeometryStream(self, focal_px, confidence)


class GeometryStream:
    def __init__(self, model, focal_px, confidence):
        self.model, self.focal_px, self.confidence = model, focal_px, confidence
        self.fov, self.training = model.apple.fov, False
        self.geometry = None

    def predict_inverse_depth(self, frames, cache):
        (frame,) = frames
        pyramid, inverse = frozen_features(self.model.apple, frame, cache, depth=True)
        self.geometry_tensors = self.model.heads.predict(frame, pyramid, self.geometry.extent, self.confidence)
        return inverse

    @torch.inference_mode()
    def step(self, rgb):
        """Accept an RGB uint8 image and return this frame's aligned outputs."""
        from depth_pro_2.model import to_normalized_tensor
        from depth_pro_2.streaming import DepthStream

        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected an RGB uint8 image.")
        if self.geometry is None:
            self.geometry = FrameGeometry.from_frame(rgb, self.model.long_side)
            focal = self.focal_px
            if focal is not None:
                focal *= self.geometry.resized[1] / self.geometry.original[1]
            self.depth_stream = DepthStream(self, WINDOW, 0, focal, mode="unbuffered")
        frame = to_normalized_tensor(self.geometry.frame(rgb), self.model.device)
        (result,) = self.depth_stream.step(frame)
        return FramePrediction(result["depth"].float().cpu().numpy(),
                               instances_in_pixels(*self.geometry_tensors, self.geometry, self.model.project.animal),
                               self.geometry, float(result["focallength_px"]))
