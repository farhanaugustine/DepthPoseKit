"""The anchor-free proposal head and padded-image coordinate conventions."""

from dataclasses import dataclass

import cv2
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_convert, nms


@dataclass(frozen=True)
class FrameGeometry:
    original: tuple[int, int]
    resized: tuple[int, int]
    padded: tuple[int, int]

    @classmethod
    def from_frame(cls, rgb, long_side):
        from depth_pro_2.model import INPUT_MULTIPLE

        h, w = rgb.shape[:2]
        scale = min(1, long_side / max(h, w)) if long_side else 1
        rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
        return cls((h, w), (rh, rw), (rh + (-rh % INPUT_MULTIPLE), rw + (-rw % INPUT_MULTIPLE)))

    def frame(self, rgb):
        if rgb.shape[:2] != self.original:
            raise ValueError("Open a new stream when the source frame dimensions change.")
        rh, rw = self.resized
        return rgb if self.resized == self.original else cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)

    @property
    def extent(self):
        rh, rw = self.resized
        ph, pw = self.padded
        return rw / pw, rh / ph

    @property
    def normalized_to_pixels(self):
        h, w = self.original
        x, y = self.extent
        return w / x, h / y


def block(in_channels, out_channels, kernel=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(8, out_channels), nn.SiLU(),
    )


class ProposalHead(nn.Module):
    def __init__(self, num_keypoints):
        super().__init__()
        self.shallow = block(48, 24)
        self.middle = block(96, 32)
        self.coarse = block(192, 24)
        self.pose = nn.Sequential(block(80, 64, 3), block(64, 48, 3), nn.Conv2d(48, 5 + 3 * num_keypoints, 1))
        with torch.no_grad():
            self.pose[-1].bias[0] = -3.0
            self.pose[-1].bias[3:5] = -2.2

    def forward(self, pyramid):
        shallow = self.shallow(F.avg_pool2d(pyramid[0].float(), 2))
        middle = self.middle(pyramid[1].float())
        coarse = F.interpolate(self.coarse(pyramid[2].float()),
                               size=middle.shape[-2:], mode="bilinear", align_corners=False)
        return self.pose(torch.cat((shallow, middle, coarse), dim=1))


def unpack(prediction):
    _, h, w = prediction.shape
    y, x = torch.meshgrid(torch.arange(h, device=prediction.device),
                          torch.arange(w, device=prediction.device), indexing="ij")
    grid = torch.stack((x, y), dim=-1).flatten(0, 1).float() + 0.5
    scale = prediction.new_tensor((w, h))
    raw = prediction.permute(1, 2, 0).reshape(h * w, -1)
    boxes = torch.cat(((grid + raw[:, 1:3]) / scale, raw[:, 3:5].sigmoid()), dim=1)
    joints = raw[:, 5:].reshape(h * w, -1, 3)
    return grid, scale, raw[:, 0], boxes, joints


def decode_boxes(prediction, valid_extent, threshold, max_instances):
    grid, scale, logits, boxes, _ = unpack(prediction)
    scores = logits.sigmoid()
    valid = (grid / scale < valid_extent).all(dim=1) & (scores >= threshold)
    candidates = torch.where(valid)[0]
    candidates = candidates[scores[candidates].argsort(descending=True)[:100]]
    boxes, scores = boxes[candidates], scores[candidates]
    corners = box_convert(boxes, "cxcywh", "xyxy").clamp_min(0)
    corners = torch.minimum(corners, valid_extent.repeat(2))
    keep = nms(corners, scores, 0.45)[:max_instances]
    return corners[keep], scores[keep]
