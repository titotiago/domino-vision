"""Hard backgrounds for the tile detector: real everyday photos, pieces cut out
of them, and drawn look-alikes (dice, buttons, keyboards, loose dots, text) that
have dots or tile-like shapes but are not dominoes."""
from __future__ import annotations

import math
import random
import string

import cv2
import numpy as np

from .render import OUT_H, OUT_W, Scene

LIGHT = [(245, 245, 245), (225, 232, 238), (200, 225, 240), (215, 215, 215), (250, 250, 250)]
DARK = [(25, 25, 25), (50, 45, 40), (60, 60, 70), (20, 30, 60)]


def load_photo(rng: random.Random, paths: list[str]) -> np.ndarray | None:
    """A random 4:3 view of a random photo, at output size (float32 BGR)."""
    for _ in range(5):
        img = cv2.imread(rng.choice(paths))
        if img is not None and min(img.shape[:2]) >= 200:
            break
    else:
        return None
    h, w = img.shape[:2]
    cw = rng.uniform(0.55, 1.0) * min(w, h * OUT_W / OUT_H)
    ch = cw * OUT_H / OUT_W
    x0, y0 = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
    crop = img[int(y0):int(y0 + ch), int(x0):int(x0 + cw)]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    if rng.random() < 0.25:
        crop = cv2.rotate(crop, rng.choice([cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]))
    out = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA if cw > OUT_W else cv2.INTER_CUBIC)
    return out.astype(np.float32)


def _colour(rng, pool=None):
    if pool is None or rng.random() < 0.35:
        return tuple(float(rng.randint(0, 255)) for _ in range(3))
    c = rng.choice(pool)
    return tuple(float(min(255, max(0, v + rng.randint(-15, 15)))) for v in c)


def _contrast(rng, body):
    lum = sum(body) / 3
    return _colour(rng, DARK if lum > 128 else LIGHT) if rng.random() < 0.8 else _colour(rng)


def _paste(bg: np.ndarray, patch: np.ndarray, cx: float, cy: float, angle: float) -> None:
    """Alpha-paste a BGRA float patch (alpha 0..1) centred at (cx, cy), rotated."""
    ph, pw = patch.shape[:2]
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, 1.0)
    M[0, 2] += cx - pw / 2
    M[1, 2] += cy - ph / 2
    layer = cv2.warpAffine(patch, M, (bg.shape[1], bg.shape[0]), flags=cv2.INTER_LINEAR)
    a = layer[..., 3:4]
    bg *= 1 - a
    bg += layer[..., :3] * a


def _body(w, h, colour, radius):
    p = np.zeros((int(h), int(w), 4), np.float32)
    r = int(min(radius, w / 2 - 1, h / 2 - 1))
    full = (*colour, 1.0)
    if r <= 0:
        p[:] = full
        return p
    cv2.rectangle(p, (r, 0), (int(w) - r - 1, int(h) - 1), full, -1)
    cv2.rectangle(p, (0, r), (int(w) - 1, int(h) - r - 1), full, -1)
    for x, y in ((r, r), (int(w) - r - 1, r), (r, int(h) - r - 1), (int(w) - r - 1, int(h) - r - 1)):
        cv2.circle(p, (x, y), r, full, -1, cv2.LINE_AA)
    return p


def _dots(p, rng, n, colour, rad, box=None):
    h, w = p.shape[:2]
    x0, y0, x1, y1 = box or (rad + 2, rad + 2, w - rad - 2, h - rad - 2)
    for _ in range(n):
        if x1 <= x0 or y1 <= y0:
            return
        cv2.circle(p, (int(rng.uniform(x0, x1)), int(rng.uniform(y0, y1))), int(max(1, rad)), (*colour, 1.0), -1, cv2.LINE_AA)


def _die(rng, u):
    s = u * rng.uniform(0.7, 1.3)
    body = _colour(rng, LIGHT + [(40, 40, 200), (40, 160, 40)])
    p = _body(s, s, body, s * 0.15)
    pip = _contrast(rng, body)
    n = rng.randint(1, 6)
    g = [0.25, 0.5, 0.75]
    spots = {1: [(1, 1)], 2: [(0, 0), (2, 2)], 3: [(0, 0), (1, 1), (2, 2)], 4: [(0, 0), (2, 0), (0, 2), (2, 2)],
             5: [(0, 0), (2, 0), (1, 1), (0, 2), (2, 2)], 6: [(0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (2, 2)]}[n]
    for i, j in spots:
        cv2.circle(p, (int(g[i] * s), int(g[j] * s)), int(max(1, s * 0.09)), (*pip, 1.0), -1, cv2.LINE_AA)
    return p


def _button(rng, u):
    d = u * rng.uniform(0.5, 1.6)
    p = np.zeros((int(d) + 2, int(d) + 2, 4), np.float32)
    body = _colour(rng, LIGHT + DARK)
    c = (int(d / 2) + 1, int(d / 2) + 1)
    cv2.circle(p, c, int(d / 2), (*body, 1.0), -1, cv2.LINE_AA)
    if rng.random() < 0.5:
        cv2.circle(p, c, int(d * 0.38), (*(v * 0.8 for v in body), 1.0), max(1, int(d * 0.04)), cv2.LINE_AA)
    pip = _contrast(rng, body)
    k = rng.choice([0, 1, 2, 4, 4])
    for i in range(k):
        a = 2 * math.pi * i / max(k, 1) + 0.6
        off = 0 if k == 1 else d * 0.14
        cv2.circle(p, (int(c[0] + off * math.cos(a)), int(c[1] + off * math.sin(a))), int(max(1, d * 0.06)), (*pip, 1.0), -1, cv2.LINE_AA)
    return p


def _strip(rng, u):
    """Long thin object with a row of dots or buttons: remote control, ruler, pen box."""
    w, h = u * rng.uniform(3.5, 8), u * rng.uniform(0.5, 1.3)
    body = _colour(rng, DARK + LIGHT)
    p = _body(w, h, body, h * rng.uniform(0, 0.4))
    pip = _contrast(rng, body)
    n = rng.randint(3, 12)
    rows = rng.choice([1, 1, 2])
    for r in range(rows):
        for i in range(n):
            x, y = (i + 0.5) / n * w, (r + 0.5) / rows * h
            if rng.random() < 0.85:
                cv2.circle(p, (int(x), int(y)), int(max(1, h * rng.uniform(0.06, 0.16))), (*pip, 1.0), -1, cv2.LINE_AA)
    return p


def _grid(rng, u):
    """Keyboard, calculator, pill pack, egg box: rows and columns of keys or dots."""
    cols, rows = rng.randint(3, 12), rng.randint(2, 6)
    cell = u * rng.uniform(0.35, 0.9)
    w, h = cols * cell + cell * 0.4, rows * cell + cell * 0.4
    body = _colour(rng, DARK + LIGHT)
    p = _body(w, h, body, cell * 0.2)
    key = _contrast(rng, body)
    round_keys = rng.random() < 0.4
    for r in range(rows):
        for c in range(cols):
            x, y = cell * 0.2 + (c + 0.5) * cell, cell * 0.2 + (r + 0.5) * cell
            if round_keys:
                cv2.circle(p, (int(x), int(y)), int(max(1, cell * 0.3)), (*key, 1.0), -1, cv2.LINE_AA)
            else:
                k = cell * 0.4
                cv2.rectangle(p, (int(x - k), int(y - k)), (int(x + k), int(y + k)), (*key, 1.0), -1)
                if rng.random() < 0.6:
                    cv2.circle(p, (int(x), int(y)), int(max(1, cell * 0.08)), (*body, 1.0), -1, cv2.LINE_AA)
    return p


def _dotted_sheet(rng, u):
    """Polka-dot napkin, coaster, card: dotted, but not tile-shaped."""
    if rng.random() < 0.5:
        w = h = u * rng.uniform(1.4, 4)
    else:
        w, h = u * rng.uniform(2.5, 6), u * rng.uniform(2.2, 5)
    body = _colour(rng, LIGHT)
    p = _body(w, h, body, u * rng.uniform(0, 0.3))
    _dots(p, rng, rng.randint(3, 40), _contrast(rng, body), u * rng.uniform(0.05, 0.14))
    return p


def _block(rng, u):
    """Plain slab with no pips: phone, box, book, eraser."""
    w, h = u * rng.uniform(1.5, 6), u * rng.uniform(1.0, 3.5)
    body = _colour(rng, DARK)
    p = _body(w, h, body, u * rng.uniform(0, 0.3))
    if rng.random() < 0.5:
        m = int(min(w, h) * 0.08) + 1
        cv2.rectangle(p, (m, m), (int(w) - m, int(h) - m), (*_colour(rng), 1.0), -1 if rng.random() < 0.5 else 2)
    return p


def _text(rng, u):
    s = "".join(rng.choice(string.ascii_letters + string.digits + " .:;i!") for _ in range(rng.randint(3, 14)))
    scale = u / 30 * rng.uniform(0.4, 1.4)
    th = max(1, int(scale * 2))
    font = rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX])
    (tw, tht), base = cv2.getTextSize(s, font, scale, th)
    pad = int(u * 0.2)
    if rng.random() < 0.5:
        body = _colour(rng, LIGHT)
        p = _body(tw + 2 * pad, tht + base + 2 * pad, body, 0)
        ink = _contrast(rng, body)
    else:
        p = np.zeros((tht + base + 2 * pad, tw + 2 * pad, 4), np.float32)
        ink = _colour(rng, DARK + LIGHT)
    mask = np.zeros(p.shape[:2], np.uint8)
    cv2.putText(mask, s, (pad, pad + tht), font, scale, 255, th, cv2.LINE_AA)
    m = (mask.astype(np.float32) / 255)[..., None]
    p[..., :3] = p[..., :3] * (1 - m) + np.array(ink, np.float32) * m
    p[..., 3:] = np.maximum(p[..., 3:], m)
    return p


def _loose_dots(rng, u):
    """Dots straight on the table with no body: crumbs, holes, stains, studs."""
    w, h = u * rng.uniform(0.8, 4), u * rng.uniform(0.8, 3)
    p = np.zeros((int(h) + 2, int(w) + 2, 4), np.float32)
    col = _colour(rng, DARK + LIGHT)
    rad = u * rng.uniform(0.05, 0.16)
    if rng.random() < 0.5:   # regular arrangement, like pips
        cols, rows = rng.randint(1, 4), rng.randint(1, 3)
        for r in range(rows):
            for c in range(cols):
                cv2.circle(p, (int((c + 0.5) / cols * w), int((r + 0.5) / rows * h)), int(max(1, rad)), (*col, 1.0), -1, cv2.LINE_AA)
    else:
        _dots(p, rng, rng.randint(2, 12), col, rad)
    return p


MAKERS = [_die, _die, _button, _button, _strip, _grid, _grid, _dotted_sheet, _block, _text, _loose_dots, _loose_dots, _loose_dots]


def _clear(avoid: np.ndarray, x: float, y: float, radius: float) -> bool:
    return len(avoid) == 0 or float(np.min(np.linalg.norm(avoid - (x, y), axis=1))) > radius


def add_lookalikes(bg: np.ndarray, rng: random.Random, avoid: np.ndarray, unit: float, n: int) -> None:
    for _ in range(n):
        p = rng.choice(MAKERS)(rng, unit)
        if rng.random() < 0.3:   # soften, like an out-of-focus or printed object
            p = cv2.GaussianBlur(p, (0, 0), rng.uniform(0.5, 1.5))
        if rng.random() < 0.3:
            p[..., 3] *= rng.uniform(0.6, 1.0)
        rad = math.hypot(*p.shape[:2]) / 2
        for _ in range(6):
            x, y = rng.uniform(0, OUT_W), rng.uniform(0, OUT_H)
            if _clear(avoid, x, y, rad + unit * 0.7):
                _paste(bg, p, x, y, rng.uniform(0, 360))
                break


def add_cutouts(bg: np.ndarray, rng: random.Random, avoid: np.ndarray, unit: float, paths: list[str], n: int) -> None:
    """Pieces of other photos lying on the table, as rectangles or ovals."""
    for _ in range(n):
        img = cv2.imread(rng.choice(paths))
        if img is None:
            continue
        h, w = img.shape[:2]
        pw, ph = int(rng.uniform(1.2, 7) * unit), int(rng.uniform(1.2, 7) * unit)
        sw, sh = min(w, int(pw * rng.uniform(0.6, 2.5))), min(h, int(ph * rng.uniform(0.6, 2.5)))
        x0, y0 = rng.randint(0, w - sw), rng.randint(0, h - sh)
        piece = cv2.resize(img[y0:y0 + sh, x0:x0 + sw], (max(8, pw), max(8, ph))).astype(np.float32)
        alpha = np.zeros(piece.shape[:2], np.float32)
        if rng.random() < 0.5:
            alpha[:] = 1
        else:
            cv2.ellipse(alpha, (piece.shape[1] // 2, piece.shape[0] // 2), (piece.shape[1] // 2 - 1, piece.shape[0] // 2 - 1), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        p = np.dstack([piece, alpha])
        rad = math.hypot(*p.shape[:2]) / 2
        for _ in range(6):
            x, y = rng.uniform(0, OUT_W), rng.uniform(0, OUT_H)
            if _clear(avoid, x, y, rad + unit * 0.7):
                _paste(bg, p, x, y, rng.uniform(0, 360))
                break


def harden(scene: Scene, placed, rng: random.Random, paths: list[str], mode: str) -> None:
    """Rewrite the scene's background in place.

    mode: "photo" (a real photo as the table), "clutter" (the drawn table with
    objects on it) or "both"."""
    cam = scene.camera
    pts = [c for p in placed for c in p.corners()] + [(e[0], e[1]) for e in scene.extras]
    avoid = cam.project(np.array(pts, np.float64)) if pts else np.zeros((0, 2))
    o = cam.project(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    unit = float(np.clip((np.linalg.norm(o[1] - o[0]) + np.linalg.norm(o[2] - o[0])) / 2, 18, 140))
    if mode in ("photo", "both"):
        photo = load_photo(rng, paths)
        if photo is not None:
            if rng.random() < 0.3:
                photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.6, 2.0))
            scene.background = photo
            scene.clutter = []
    if mode in ("clutter", "both"):
        add_cutouts(scene.background, rng, avoid, unit, paths, rng.randint(0, 4))
        add_lookalikes(scene.background, rng, avoid, unit, rng.randint(2, 10))
    np.clip(scene.background, 0, 255, out=scene.background)
