"""Single-class box IoU and pose OKS AP at thresholds 0.50 to 0.95."""

import numpy as np


THRESHOLDS = np.arange(50, 100, 5) / 100
CONFIDENCE_THRESHOLD = 0.15


def iou_matrix(pred, truth):
    a = np.asarray(pred, dtype=float).reshape(-1, 4)
    b = np.asarray(truth, dtype=float).reshape(-1, 4)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    inter = (np.minimum(a[:, None, 2:], b[None, :, 2:]) -
             np.maximum(a[:, None, :2], b[None, :, :2])).clip(min=0).prod(axis=2)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def oks_matrix(pred, truth, sigmas):
    result = np.zeros((len(pred), len(truth)))
    ignored = np.zeros(len(truth), dtype=bool)
    points = np.asarray([item["keypoints_xy_confidence"] for item in pred], dtype=float)
    for j, item in enumerate(truth):
        visible = np.array([point is not None for point in item["points"]])
        if not visible.any():
            ignored[j] = True
        elif len(pred):
            expected = np.asarray([point for point in item["points"] if point is not None])
            x1, y1, x2, y2 = item["box"]
            area = (x2 - x1) * (y2 - y1)
            distance_squared = np.square(points[:, visible, :2] - expected).sum(axis=-1)
            result[:, j] = np.exp(-distance_squared / (2 * area * (2 * sigmas[visible]) ** 2)).mean(axis=1)
    return result, ignored


def average_precision(images, kind, sigmas, *, on_match=None):
    cases, candidates = [], []
    for image, (pred, truth) in enumerate(images):
        iou = iou_matrix([item["box_xyxy"] for item in pred], [item["box"] for item in truth])
        if kind == "pose":
            similarities, ignored = oks_matrix(pred, truth, sigmas)
        else:
            similarities, ignored = iou, np.zeros(len(truth), dtype=bool)
        cases.append((similarities, ignored, iou))
        candidates.extend((float(item["score"]), image, i) for i, item in enumerate(pred))
    positives = sum(int((~ignored).sum()) for _, ignored, _ in cases)
    operating_point = {"precision50": None, "recall50": None, "confidence_threshold": CONFIDENCE_THRESHOLD}
    if not positives:
        return {"map50_95": None, "ap50": None, "ap75": None, "instances": 0, **operating_point}
    candidates.sort(key=lambda row: -row[0])
    scores = []
    for threshold in THRESHOLDS:
        at_operating_point = threshold == 0.5
        used = [ignored.copy() for _, ignored, _ in cases]
        outcomes = []
        retained = 0
        for confidence, image, index in candidates:
            quality, ignored, iou = cases[image]
            valid = np.where(used[image], -1, quality[index])
            if len(valid) and valid.max() >= threshold:
                chosen = valid.argmax()
                used[image][chosen] = True
                outcomes.append(1)
                if on_match is not None and at_operating_point and confidence >= CONFIDENCE_THRESHOLD:
                    on_match(images[image][0][index], images[image][1][chosen], float(valid[chosen]))
            elif not (ignored & (iou[index] >= 0.5)).any():
                outcomes.append(0)
            else:
                continue
            if at_operating_point and confidence >= CONFIDENCE_THRESHOLD:
                retained += 1
        tp = np.cumsum(outcomes, dtype=float)
        if at_operating_point:
            true_positives = float(tp[retained - 1]) if retained else 0.0
            operating_point["precision50"] = true_positives / retained if retained else 0.0
            operating_point["recall50"] = true_positives / positives
        if not len(tp):
            scores.append(0.0)
            continue
        recall = tp / positives
        precision = np.maximum.accumulate((tp / np.arange(1, len(tp) + 1))[::-1])[::-1]
        indices = recall.searchsorted(np.linspace(0, 1, 101), side="left")
        scores.append(float(np.where(indices < len(precision), precision[np.minimum(indices, len(precision) - 1)], 0).mean()))
    return {"map50_95": float(np.mean(scores)), "ap50": scores[0], "ap75": scores[5], "instances": positives,
            **operating_point}


def box_and_landmark_metrics(images, keypoints):
    """Measure source-pixel errors on the operating point's one-to-one box matches."""
    ious, center_errors, edge_errors = [], [], []
    landmark_errors = [[] for _ in keypoints]
    landmark_hits = [0] * len(keypoints)
    landmark_labels = [0] * len(keypoints)

    for _, truth in images:
        for instance in truth:
            for i, point in enumerate(instance["points"]):
                landmark_labels[i] += point is not None

    def record(predicted, truth, iou):
        expected_box = np.asarray(truth["box"], dtype=float)
        delta = np.asarray(predicted["box_xyxy"], dtype=float) - expected_box
        ious.append(iou)
        center_errors.append(np.linalg.norm((delta[:2] + delta[2:]) / 2))
        edge_errors.append(np.abs(delta).mean())
        tolerance = 0.05 * np.linalg.norm(expected_box[2:] - expected_box[:2])
        for i, (guess, point) in enumerate(zip(predicted["keypoints_xy_confidence"], truth["points"])):
            if point is not None:
                error = np.hypot(guess[0] - point[0], guess[1] - point[1])
                landmark_errors[i].append(error)
                landmark_hits[i] += error <= tolerance

    bbox = average_precision(images, "bbox", None, on_match=record)
    return bbox, {
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "iou_threshold": 0.50,
        "boxes": {"matched": len(ious), "labeled": bbox["instances"],
                  "mean_iou": float(np.mean(ious)) if ious else None,
                  "mean_center_error_px": float(np.mean(center_errors)) if ious else None,
                  "mean_edge_error_px": float(np.mean(edge_errors)) if ious else None},
        "keypoints": [
            {"name": name, "matched": len(errors), "labeled": labels,
             "mean_error_px": float(np.mean(errors)) if errors else None,
             "median_error_px": float(np.median(errors)) if errors else None,
             "pck05": float(hits / len(errors)) if errors else None}
            for name, errors, labels, hits in zip(keypoints, landmark_errors, landmark_labels, landmark_hits)
        ],
    }
