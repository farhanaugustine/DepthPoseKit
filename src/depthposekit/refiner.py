"""Local heatmap landmarks and bounded box corrections on detector proposals."""

import torch
from torch import nn
from torch.nn import functional as F


CROP_SIZE = 96
CROP_CONTEXT = 1.25


def context_boxes(boxes, factor=CROP_CONTEXT):
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    radius = factor * (boxes[:, 2:] - boxes[:, :2]).clamp_min(1e-4) / 2
    return torch.cat((center - radius, center + radius), dim=1)


def sample_boxes(image, regions, size=CROP_SIZE):
    samples = (torch.arange(size, device=image.device, dtype=image.dtype) + 0.5) / size
    y, x = torch.meshgrid(samples, samples, indexing="ij")
    xy = regions[:, None, None, :2] + (regions[:, None, None, 2:] - regions[:, None, None, :2]) * torch.stack((x, y), dim=-1)
    return F.grid_sample(image.expand(len(regions), -1, -1, -1), 2 * xy - 1,
                         align_corners=False, padding_mode="border")


def conv(cin, cout, stride=1, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class Refiner(nn.Module):
    def __init__(self, num_keypoints):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.stem = nn.Sequential(conv(1, 24, stride=2), conv(24, 24))
        self.down1 = nn.Sequential(conv(24, 40, stride=2), conv(40, 40))
        self.down2 = nn.Sequential(conv(40, 64, stride=2), conv(64, 64))
        self.body = nn.Sequential(conv(64, 96, stride=2), conv(96, 96), conv(96, 96))
        self.up2 = conv(96 + 64, 64)
        self.up1 = conv(64 + 40, 40)
        self.up0 = conv(40 + 24, 32)
        self.heatmap = nn.Conv2d(32, num_keypoints, 1)
        self.box = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(384, 64),
                                 nn.SiLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.box[-1].weight)
        nn.init.zeros_(self.box[-1].bias)

    def forward(self, crop):
        x0 = self.stem(crop)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x = self.body(x2)
        delta = self.box(x).float().tanh()
        center = 0.5 + 0.18 * delta[:, :2]
        radius = (0.5 / CROP_CONTEXT) * (0.32 * delta[:, 2:]).exp()
        boxes = torch.cat((center - radius, center + radius), dim=1)
        for skip, merge in ((x2, self.up2), (x1, self.up1), (x0, self.up0)):
            x = merge(torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), dim=1))
        return self.heatmap(x).float(), boxes

    def frame(self, frame, boxes, extent):
        if not len(boxes):
            return boxes, boxes.new_empty((0, self.num_keypoints, 3))
        # Reverse ImageNet normalization on the green channel and map to [-1, 1].
        gray = (frame[None, 1:2].float() * 0.224 + 0.456) * 2 - 1
        regions = context_boxes(boxes / extent.repeat(2))
        heatmaps, refined = self(sample_boxes(gray, regions))
        points, scores = heatmap_points(heatmaps)
        origin, size = regions[:, :2], regions[:, 2:] - regions[:, :2]
        xy = (origin[:, None] + size[:, None] * points).clamp(0, 1) * extent
        refined = (origin.repeat(1, 2) + size.repeat(1, 2) * refined).clamp(0, 1) * extent.repeat(2)
        return refined, torch.cat((xy, scores[..., None]), dim=-1)


def heatmap_grid(heatmaps):
    h, w = heatmaps.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=heatmaps.device), torch.arange(w, device=heatmaps.device), indexing="ij")
    return torch.stack((x, y), dim=-1).flatten(0, 1), heatmaps.new_tensor((w, h))


def heatmap_points(heatmaps):
    grid, size = heatmap_grid(heatmaps)
    probability = heatmaps.flatten(2).softmax(dim=-1)
    peaks = grid[probability.argmax(dim=-1)]
    local = (grid - peaks[..., None, :]).abs().amax(dim=-1) <= 2
    weights = probability * local
    mass = weights.sum(dim=-1)
    points = (weights @ (grid + 0.5)) / mass.clamp_min(1e-8)[..., None] / size
    return points, mass
