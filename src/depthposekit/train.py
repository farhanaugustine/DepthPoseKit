"""Fine-tune only the box proposal and landmark refinement heads."""

import csv
import json
import math
import random
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import box_convert, generalized_box_iou_loss

from .data import SPLITS, dataset_images, load_labels, read_image, validate_instances
from .geometry import FrameGeometry, unpack
from .metrics import average_precision, box_and_landmark_metrics
from .model import (GeometryHeads, frozen_features, initialize_heads, instances_in_pixels, load_apple,
                    read_checkpoint, resolve_device, sha256, write_checkpoint)
from .project import Project, write_json
from .refiner import context_boxes, heatmap_grid, sample_boxes


def samples(dataset, labels, project):
    images = dataset_images(dataset)
    annotations = load_labels(labels, project)
    result = {split: [] for split in SPLITS}
    for name, item in annotations.items():
        if name not in images:
            raise ValueError(f"Annotation refers to an unknown image: {name}")
        path, split = images[name]
        validate_instances(item["instances"], project, *item["size"])
        result[split].append((path, item))
    return result


def read_sample(path, item, device, long_side):
    from depth_pro_2.model import to_normalized_tensor

    rgb = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2RGB)
    if rgb.shape[:2][::-1] != tuple(item["size"]):
        raise ValueError(f"Image dimensions changed since annotation: {path}")
    geometry = FrameGeometry.from_frame(rgb, long_side)
    return to_normalized_tensor(geometry.frame(rgb), device), geometry


def detector_loss(prediction, boxes, points, extent):
    grid, scale, logits, predicted, joints = unpack(prediction)
    valid = (grid / scale < extent).all(dim=1)
    positive = torch.zeros_like(valid)
    box_loss = point_loss = visibility_loss = predicted.sum() * 0
    if len(boxes):
        target = box_convert(boxes, "xyxy", "cxcywh")
        distance, assigned = ((grid[:, None] - target[None, :, :2] * scale).square().sum(dim=-1)).min(dim=1)
        positive = valid & (distance <= 2)
        if positive.any():
            assignment = assigned[positive]
            truth = target[assignment]
            matched = predicted[positive]
            box_loss = (generalized_box_iou_loss(box_convert(matched, "cxcywh", "xyxy"), boxes[assignment],
                                                reduction="mean") + F.smooth_l1_loss(matched, truth, beta=0.1))
            visible = points[assignment, :, 2] > 0
            relative = (points[assignment, :, :2] - truth[:, None, :2]) / truth[:, None, 2:]
            error = F.smooth_l1_loss(joints[positive, :, :2], relative, beta=0.1, reduction="none")
            point_loss = (error * visible[..., None]).sum() / (2 * visible.sum()).clamp_min(1)
            visibility_loss = F.binary_cross_entropy_with_logits(joints[positive, :, 2], visible.float())
    prob = logits.sigmoid()
    weight = torch.where(positive, 0.75 * (1 - prob).square(), 0.25 * prob.square())
    objectness = (F.binary_cross_entropy_with_logits(logits, positive.float(), reduction="none") *
                  weight * valid).sum() / positive.sum().clamp_min(1)
    return objectness, box_loss, point_loss, visibility_loss


def crop_loss(head, frame, boxes, points):
    if not len(boxes):
        return frame.new_zeros(()), frame.new_zeros(())
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    span = boxes[:, 2:] - boxes[:, :2]
    center = center + span * (torch.rand_like(center) - 0.5) * 0.27
    span = span * (0.86 + torch.rand_like(span) * 0.28)
    regions = context_boxes(torch.cat((center - span / 2, center + span / 2), dim=1))
    origin, size = regions[:, :2], regions[:, 2:] - regions[:, :2]
    xy = (points[..., :2] - origin[:, None]) / size[:, None]
    targets = (boxes - origin.repeat(1, 2)) / size.repeat(1, 2)
    gray = (frame[None, 1:2].float() * 0.224 + 0.456) * 2 - 1
    heatmaps, refined = head(sample_boxes(gray, regions))
    grid, shape = heatmap_grid(heatmaps)
    visible = (points[..., 2] > 0) & ((xy >= 0) & (xy <= 1)).all(dim=-1)
    distance2 = (grid + 0.5 - xy[..., None, :] * shape).square().sum(dim=-1)
    target = (-distance2 / (2 * 1.5**2)).softmax(dim=-1)
    points_loss = -(target * heatmaps.flatten(2).log_softmax(dim=-1)).sum(dim=-1)
    box_loss = generalized_box_iou_loss(refined, targets, reduction="mean") + F.smooth_l1_loss(refined, targets)
    return box_loss, (points_loss * visible).sum() / visible.sum().clamp_min(1)


def targets(item, device, n):
    w, h = item["size"]
    instances = item["instances"]
    boxes = torch.tensor([row["box"] for row in instances], device=device, dtype=torch.float32).reshape(-1, 4)
    boxes /= boxes.new_tensor((w, h, w, h))
    values = [[(p[0] / w, p[1] / h, 1) if p is not None else (0, 0, 0) for p in row["points"]]
              for row in instances]
    return boxes, boxes.new_tensor(values).reshape(-1, n, 3)


@torch.inference_mode()
def evaluate(apple, heads, data, device, size, *, on_frame=None):
    heads.eval()
    results = []
    for index, (path, item) in enumerate(data, 1):
        frame, geometry = read_sample(path, item, device, size)
        pyramid, _ = frozen_features(apple, frame)
        prediction = heads.predict(frame, pyramid, geometry.extent, 0.001)
        results.append((instances_in_pixels(*prediction, geometry, heads.project.animal), item["instances"]))
        if on_frame is not None:
            on_frame(index)
    sigmas = np.array(heads.project.sigmas)
    bbox, localization = box_and_landmark_metrics(results, heads.project.keypoints)
    return {"images": len(data), "bbox": bbox, "pose": average_precision(results, "pose", sigmas),
            "localization": localization}


def plot_metrics(out, history):
    from matplotlib import colormaps
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    epochs = [row["epoch"] for row in history]
    specs = (
        ("losses.png", "Training losses", ("objectness", "detector_box", "detector_pose", "refiner_box", "heatmap", "visibility")),
        ("bbox-ap.png", "Validation box AP", ("map50_95", "ap50", "ap75")),
        ("pose-ap.png", "Validation pose AP", ("map50_95", "ap50", "ap75")),
    )
    for filename, title, keys in specs:
        panel = Figure(figsize=(8, 4.2), layout="constrained")
        axes = panel.subplots()
        axes.set_title(title, loc="left", fontweight="semibold")
        axes.set(xlabel="Epoch", ylabel="Mean loss" if filename == "losses.png" else "Average precision")
        axes.set_axisbelow(True)
        axes.spines[:].set_visible(False)
        axes.tick_params(axis="both", length=0)
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        if filename != "losses.png":
            axes.set_ylim(0, 1.02)
            axes.yaxis.set_major_formatter(PercentFormatter(1))
        for index, key in enumerate(keys):
            if filename == "losses.png":
                values = [row["loss"][key] for row in history]
            else:
                group = filename.split("-")[0]
                values = [row["validation"][group][key] for row in history]
            if any(value is not None for value in values):
                label = {"map50_95": "mAP50–95", "ap50": "AP50", "ap75": "AP75"}.get(key, key.replace("_", " ").capitalize())
                axes.plot(epochs, values, marker="o", markersize=3.5, linewidth=1.7, label=label,
                          color=colormaps["tab10"].colors[index])
        if axes.has_data():
            axes.grid(axis="y", alpha=0.25)
            axes.legend(frameon=False, ncols=2)
            panel.savefig(out / filename, dpi=180)


def fit(args, *, progress=None, on_epoch=None):
    if args.epochs < 1 or not 0 < args.lr < math.inf or args.long_side < 0:
        raise ValueError("Choose a positive epoch count and learning rate and a nonnegative image size.")

    def report(phase, epoch=None, frames=None):
        if progress is not None:
            progress(phase=phase, epoch=epoch, epochs=args.epochs, frames=frames)

    def frame_reporter(phase, total, epoch=None):
        if progress is None:
            return None
        report(phase, epoch, (0, total) if total else None)
        last_update = monotonic()

        def on_frame(completed):
            nonlocal last_update
            now = monotonic()
            if completed == total or now - last_update >= 0.5:
                report(phase, epoch, (completed, total))
                last_update = now

        return on_frame

    report("preparing_data")
    project = Project.read(args.project)
    data = samples(args.data, args.labels, project)
    if not data["train"] or not any(item["instances"] for _, item in data["train"]):
        raise ValueError("Save at least one training annotation with an animal.")
    report("loading_weights")
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    apple_hash = sha256(args.apple_weights)
    if args.geometry is None:
        heads = GeometryHeads(project)
    else:
        source, weights, metadata = read_checkpoint(args.geometry)
        if metadata["apple_sha256"] != apple_hash:
            raise ValueError("The starting geometry checkpoint was trained against a different Apple model.")
        heads = initialize_heads(project, weights, source)
    heads.to(device)
    apple = load_apple(args.apple_weights, device)
    assert not any(param.requires_grad for param in apple.parameters())
    optimizer = torch.optim.AdamW(heads.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "run.json", {"apple_sha256": apple_hash, "project": json.loads(project.metadata()),
               "oks_sigmas": project.sigmas, "annotated_images": {split: len(rows) for split, rows in data.items()},
               "epochs": args.epochs, "long_side": args.long_side, "seed": args.seed, "lr": args.lr})
    keys = ("objectness", "detector_box", "detector_pose", "visibility", "refiner_box", "heatmap")
    history, best_score = [], -math.inf
    with (args.out / "metrics.jsonl").open("w", encoding="utf-8") as metric_file:
        for epoch in range(1, args.epochs + 1):
            heads.train()
            rng.shuffle(data["train"])
            sums = np.zeros(len(keys))
            on_frame = frame_reporter("training", len(data["train"]), epoch)
            for index, (path, item) in enumerate(data["train"], 1):
                frame, geometry = read_sample(path, item, device, args.long_side)
                pyramid, _ = frozen_features(apple, frame)
                prediction = heads.detector(pyramid)[0]
                extent = prediction.new_tensor(geometry.extent)
                boxes, points = targets(item, device, len(project.keypoints))
                padded = torch.cat((points[..., :2] * extent, points[..., 2:]), dim=-1)
                detector = detector_loss(prediction, boxes * extent.repeat(2), padded, extent)
                refine = crop_loss(heads.refiner, frame, boxes, points)
                loss = sum(weight * term for weight, term in zip((1, 2, 4, 0.5, 2, 1), (*detector, *refine)))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(heads.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
                sums += [float(x.detach()) for x in (*detector, *refine)]
                if on_frame is not None:
                    on_frame(index)
            validation = evaluate(apple, heads, data["val"], device, args.long_side,
                                  on_frame=frame_reporter("validating", len(data["val"]), epoch))
            report("saving_checkpoint", epoch)
            row = {"epoch": epoch, "loss": dict(zip(keys, (sums / len(data["train"])).tolist())), "validation": validation}
            history.append(row)
            metric_file.write(json.dumps(row, allow_nan=False) + "\n")
            metric_file.flush()
            write_checkpoint(args.out / "last.safetensors", heads, apple_hash, args.long_side, epoch=epoch)
            available = [section["map50_95"] for section in (validation["bbox"], validation["pose"])
                         if section["map50_95"] is not None]
            score = sum(available) / len(available) if available else -math.inf
            if score > best_score:
                best_score = score
                write_checkpoint(args.out / "best.safetensors", heads, apple_hash, args.long_side, epoch=epoch)
            if on_epoch is not None:
                on_epoch(epoch)
            print(json.dumps(row, allow_nan=False), flush=True)
    chosen = args.out / ("best.safetensors" if math.isfinite(best_score) else "last.safetensors")
    _, weights, meta = read_checkpoint(chosen)
    heads.load_state_dict(weights, strict=True)
    test = evaluate(apple, heads, data["test"], device, args.long_side,
                    on_frame=frame_reporter("testing", len(data["test"])) if data["test"] else None)
    report("writing_reports")
    selected_epoch = int(meta["epoch"])
    write_json(args.out / "test.json", {"checkpoint": chosen.name, "epoch": selected_epoch, **test})
    validation = history[selected_epoch - 1]["validation"]
    if validation["images"]:
        write_json(args.out / "validation-diagnostics.json", {"checkpoint": chosen.name, "epoch": selected_epoch,
                   "images": validation["images"], **validation["localization"]})
    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        scores = ("map50_95", "ap50", "ap75", "precision50", "recall50", "confidence_threshold")
        writer.writerow(["epoch", *keys, *(f"{group}_{key}" for group in ("bbox", "pose") for key in scores)])
        for row in history:
            writer.writerow([row["epoch"], *row["loss"].values(),
                             *(row["validation"][group][key] for group in ("bbox", "pose") for key in scores)])
    plot_metrics(args.out, history)
    return chosen
