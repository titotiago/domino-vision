"""Tile geometry, half-tile crops and the pip classifier."""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn

CROP = 40


def rect_from_quad(quad) -> tuple[float, float, float, float, float, float]:
    """(cx, cy, ux, uy, length, width) of the best-fit rectangle; u is the long axis."""
    (cx, cy), _, _ = cv2.minAreaRect(np.asarray(quad, np.float32))
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(quad, np.float32)))
    e1, e2 = box[1] - box[0], box[2] - box[1]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if l1 >= l2:
        u, length, width = e1 / max(l1, 1e-6), l1, l2
    else:
        u, length, width = e2 / max(l2, 1e-6), l2, l1
    return float(cx), float(cy), float(u[0]), float(u[1]), length, width


def half_crops(image: np.ndarray, rect, size: int = CROP, pad: float = 1.08) -> list[np.ndarray]:
    """Two straightened crops: half 0 at centre - u*length/4, half 1 at centre + u*length/4."""
    cx, cy, ux, uy, length, width = rect
    vx, vy = -uy, ux
    out = []
    for sgn in (-1, 1):
        hx, hy = cx + sgn * ux * length / 4, cy + sgn * uy * length / 4
        a, b = length / 4 * pad, width / 2 * pad
        src = np.float32([
            [hx - ux * a - vx * b, hy - uy * a - vy * b],
            [hx + ux * a - vx * b, hy + uy * a - vy * b],
            [hx - ux * a + vx * b, hy - uy * a + vy * b],
        ])
        # A half larger than the crop is first straightened at a multiple of the
        # crop size and then averaged down; shrinking in one step would skip pixels.
        k = int(min(4, max(1, math.ceil(2 * max(a, b) / size))))
        dst = np.float32([[0, 0], [size * k, 0], [0, size * k]])
        M = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(image, M, (size * k, size * k), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(crop if k == 1 else cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
    return out


class HalfNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.features = nn.Sequential(
            block(3, 32), block(32, 32), nn.MaxPool2d(2),
            block(32, 64), block(64, 64), nn.MaxPool2d(2),
            block(64, 128), nn.MaxPool2d(2),
            block(128, 160), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(160, 7))

    def forward(self, x):
        return self.head(self.features(x))


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    """uint8 BGR (N, H, W, 3) -> float (N, 3, H, W) with per-crop contrast normalisation."""
    x = torch.from_numpy(np.ascontiguousarray(crops)).float().permute(0, 3, 1, 2) / 255.0
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(0.03)
    return (x - mean) / std


class HalfReader:
    def __init__(self, weights: str, device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.net = HalfNet()
        self.net.load_state_dict(torch.load(weights, map_location="cpu"))
        self.net.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """Probabilities (N, 7), averaged over the four rotations of each crop."""
        if not crops:
            return np.zeros((0, 7), np.float32)
        x = to_tensor(np.stack(crops)).to(self.device)
        probs = sum(torch.softmax(self.net(torch.rot90(x, k, (2, 3))), 1) for k in range(4)) / 4
        return probs.cpu().numpy()
