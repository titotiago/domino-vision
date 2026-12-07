"""Image in, board reading out."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .chain import BoardReading, TileObs, read_board
from .halves import HalfReader, half_crops, rect_from_quad

NAMES_DEFAULT = ("runs/obb/runs/tiles_flat/weights/best.pt", "runs/halves.pt")


@dataclass
class Result:
    reading: BoardReading
    obs: list[TileObs]
    quads: list[np.ndarray]


class DominoReader:
    def __init__(self, detector: str = NAMES_DEFAULT[0], halves: str = NAMES_DEFAULT[1], imgsz: int = 800,
                 conf: float = 0.5, device: str | None = None):
        from ultralytics import YOLO

        self.det = YOLO(detector)
        self.halves = HalfReader(halves, device)
        self.imgsz, self.conf, self.device = imgsz, conf, self.halves.device

    def _boxes(self, image: np.ndarray, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
        """Detected tiles as rows (cx, cy, w, h, angle, score), shifted by (dx, dy)."""
        r = self.det.predict(image, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        if r.obb is None or len(r.obb) == 0:
            return np.zeros((0, 6), np.float32)
        b = np.concatenate([r.obb.xywhr.cpu().numpy(), r.obb.conf.cpu().numpy()[:, None]], 1).astype(np.float32)
        b[:, 0] += dx
        b[:, 1] += dy
        return b

    def detect(self, image: np.ndarray) -> list[np.ndarray]:
        """Tile outlines (4 corners each).

        The detector sees the picture shrunk to `imgsz`, so tiles far from the
        camera become too small for it. When the first look finds only small
        tiles, or nothing, it looks again at closer crops of the picture."""
        h, w = image.shape[:2]
        first = self._boxes(image)
        look = zoom_crops(first, w, h, self.imgsz)
        if not look:
            return [_corners(b) for b in first]
        _, crops = look
        found = []
        for x0, y0, x1, y1 in crops:
            b = self._boxes(image[y0:y1, x0:x1], x0, y0)
            # a tile cut by the side of a crop shows up whole in the neighbouring crop
            keep = [not _touches_inner_side(_corners(t), (x0, y0, x1, y1), (w, h)) for t in b]
            found.append(b[np.array(keep, bool)] if len(b) else b)
        # The closer look gives the better outlines, so it wins wherever it found
        # a tile; a tile only the first look found (blur can hide it up close) is kept.
        close = rotated_nms(np.concatenate(found))
        extra = [b for b in first if not any(_inside(b, c) or _inside(c, b) for c in close)]
        return [_corners(b) for b in ([*close, *extra])]

    def read(self, image: np.ndarray) -> Result:
        quads = self.detect(image)
        return self.read_quads(image, quads)

    def read_quads(self, image: np.ndarray, quads: list[np.ndarray]) -> Result:
        rects = [rect_from_quad(q) for q in quads]
        crops = [c for r in rects for c in half_crops(image, r)]
        probs = self.halves(crops)
        obs = [TileObs(*r, probs[2 * i], probs[2 * i + 1]) for i, r in enumerate(rects)]
        reading = read_board(obs)
        _picture_checks(reading, obs, quads, image.shape)
        return Result(reading, obs, quads)


ZOOM_BELOW = 30.0     # look closer when tiles are narrower than this, in detector pixels
ZOOM = 1.6            # ...by at least this factor
NMS_IOU = 0.7


def _corners(b) -> np.ndarray:
    cx, cy, bw, bh, r = (float(v) for v in b[:5])
    c, s = np.cos(r), np.sin(r)
    u, v = np.array([c, s]) * bw / 2, np.array([-s, c]) * bh / 2
    o = np.array([cx, cy])
    return np.float32([o - u - v, o + u - v, o + u + v, o - u + v])


def _inside(a, b) -> bool:
    """True if the centre of box a lies inside box b."""
    dx, dy = float(a[0] - b[0]), float(a[1] - b[1])
    c, s = np.cos(float(b[4])), np.sin(float(b[4]))
    return abs(dx * c + dy * s) < b[2] / 2 and abs(-dx * s + dy * c) < b[3] / 2


def _touches_inner_side(quad: np.ndarray, crop, size, m: float = 3.0) -> bool:
    """True if the outline reaches a side of the crop that is not a side of the picture."""
    x0, y0, x1, y1 = crop
    w, h = size
    return bool((x0 > 0 and quad[:, 0].min() < x0 + m) or (x1 < w and quad[:, 0].max() > x1 - m) or
                (y0 > 0 and quad[:, 1].min() < y0 + m) or (y1 < h and quad[:, 1].max() > y1 - m))


def zoom_crops(boxes: np.ndarray, w: int, h: int, imgsz: int):
    """Where to look again, more closely: (region, crops), each (x0, y0, x1, y1) in
    picture pixels, or None if the first look was close enough."""
    scale = imgsz / max(w, h)
    if scale >= 1:
        return None
    limit = max(w, h) / ZOOM          # longest crop side that still gives the zoom
    if len(boxes) == 0:
        region, overlap = (0, 0, w, h), 0.25 * limit
    else:
        width = float(np.median(np.minimum(boxes[:, 2], boxes[:, 3])))
        length = float(np.median(np.maximum(boxes[:, 2], boxes[:, 3])))
        if width * scale >= ZOOM_BELOW:
            return None
        pts = np.concatenate([_corners(b) for b in boxes])
        pad = 3.0 * length                # room for tiles the first look missed
        region = (max(0, int(pts[:, 0].min() - pad)), max(0, int(pts[:, 1].min() - pad)),
                  min(w, int(pts[:, 0].max() + pad)), min(h, int(pts[:, 1].max() + pad)))
        overlap = max(0.2 * limit, 2.5 * length)
    x0, y0, x1, y1 = region

    def spans(a, b):
        if b - a <= limit:
            return [(a, b)]
        n = int(np.ceil((b - a - overlap) / (limit - overlap)))
        step = (b - a - limit) / max(n - 1, 1)
        return [(int(a + i * step), int(a + i * step + limit)) for i in range(n)]

    return region, [(xa, ya, xb, yb) for ya, yb in spans(y0, y1) for xa, xb in spans(x0, x1)]


def _cov(b):
    a, c = b[:, 2] ** 2 / 12, b[:, 3] ** 2 / 12
    cos, sin = np.cos(b[:, 4]), np.sin(b[:, 4])
    return a * cos ** 2 + c * sin ** 2, a * sin ** 2 + c * cos ** 2, (a - c) * cos * sin


def rotated_nms(boxes: np.ndarray, iou: float = NMS_IOU) -> np.ndarray:
    """Drop repeated outlines of the same tile, keeping the most confident
    (overlap measured as the detector's own probabilistic IoU)."""
    if len(boxes) < 2:
        return boxes
    boxes = boxes[np.argsort(-boxes[:, 5])]
    a, b, c = _cov(boxes)
    keep: list[int] = []
    eps = 1e-7
    for i in range(len(boxes)):
        ok = True
        for k in keep:
            den = (a[i] + a[k]) * (b[i] + b[k]) - (c[i] + c[k]) ** 2
            dx, dy = boxes[k, 0] - boxes[i, 0], boxes[i, 1] - boxes[k, 1]
            t1 = ((a[i] + a[k]) * dy ** 2 + (b[i] + b[k]) * dx ** 2) / (den + eps) * 0.25
            t2 = ((c[i] + c[k]) * dx * dy) / (den + eps) * 0.5
            t3 = np.log(den / (4 * np.sqrt(max(a[i] * b[i] - c[i] ** 2, 0) * max(a[k] * b[k] - c[k] ** 2, 0)) + eps) + eps) * 0.5
            bd = min(100.0, max(eps, t1 + t2 + t3))
            if 1 - np.sqrt(1 - np.exp(-bd) + eps) >= iou:
                ok = False
                break
        if ok:
            keep.append(i)
    return boxes[keep]


EDGE = 0.012          # fraction of the shorter picture side
SHAPE = (0.9, 4.5)    # believable length / width of a tile seen at an angle
MIN_WIDTH = 0.021     # tiles narrower than this fraction of the shorter picture side are too far to trust


def _picture_checks(reading: BoardReading, obs: list[TileObs], quads: list[np.ndarray], shape) -> None:
    """Checks that need the picture, not just the tiles: a chain that runs to
    the edge of the frame probably continues outside it, and a box that is not
    tile-shaped is probably not a tile."""
    h, w = shape[:2]
    m = EDGE * min(h, w)
    for q, o, v in zip(quads, obs, reading.values):
        if v[0] < 0:
            continue  # not part of the chain
        if q[:, 0].min() < m or q[:, 1].min() < m or q[:, 0].max() > w - m or q[:, 1].max() > h - m:
            reading.problems.append("the chain reaches the edge of the picture")
            break
    for o, v in zip(obs, reading.values):
        if v[0] >= 0 and not SHAPE[0] <= o.length / max(o.width, 1e-6) <= SHAPE[1]:
            reading.problems.append("a detected tile has an odd shape")
            break
    widths = [o.width for o, v in zip(obs, reading.values) if v[0] >= 0]
    if widths and float(np.median(widths)) < MIN_WIDTH * min(h, w):
        # far-away tiles get missed, and a chain with missed tiles reads as a shorter, wrong chain
        reading.problems.append("the tiles are too far away")
    reading.valid = reading.ends is not None and not reading.problems


def draw(image: np.ndarray, res: Result, text: str | None = None) -> np.ndarray:
    out = image.copy()
    ok = res.reading.valid
    for q, o, v in zip(res.quads, res.obs, res.reading.values):
        cv2.polylines(out, [q.astype(np.int32)], True, (0, 200, 0) if ok else (0, 160, 255), 2, cv2.LINE_AA)
        for h in (0, 1):
            x, y = o.half(h)
            val = v[h] if v[h] >= 0 else int((o.p0 if h == 0 else o.p1).argmax())
            cv2.putText(out, str(val), (int(x) - 8, int(y) + 8), 0, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, str(val), (int(x) - 8, int(y) + 8), 0, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    for (x, y), v in zip(res.reading.end_points, res.reading.raw_ends):
        cv2.circle(out, (int(x), int(y)), 34, (0, 0, 255), 4, cv2.LINE_AA)
    label = text or (f"ends {res.reading.ends}" if ok else "unsure: " + "; ".join(res.reading.problems[:2]))
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, label, (12, 31), 0, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out
