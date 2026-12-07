"""Procedural renderer: tiles on a table seen through a tilted camera, with ground truth."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from .layout import Placed

OUT_W, OUT_H = 1280, 960

PIP_LAYOUT = {
    0: [],
    1: [(0, 0)],
    2: [(-1, -1), (1, 1)],
    3: [(-1, -1), (0, 0), (1, 1)],
    4: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
    5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
    6: [(-1, -1), (0, -1), (1, -1), (-1, 1), (0, 1), (1, 1)],
}


# ---------------------------------------------------------------- style

@dataclass
class Style:
    body: tuple
    pip_colors: list
    line: tuple
    pin: tuple | None
    corner: float
    pip_r: float
    pip_off: float
    line_w: float
    border: float
    thickness: float
    six_across: bool
    seed: int
    back: tuple = (0, 0, 0)


def _jit(c, rng, amt=12):
    return tuple(int(min(255, max(0, v + rng.randint(-amt, amt)))) for v in c)


def random_style(rng: random.Random) -> Style:
    kind = rng.random()
    if kind < 0.62:
        body = _jit(rng.choice([(235, 240, 245), (215, 232, 240), (200, 225, 238), (245, 245, 245), (225, 225, 225)]), rng, 8)
        dark_body = False
    elif kind < 0.84:
        body = _jit(rng.choice([(25, 25, 25), (40, 35, 35), (50, 30, 20)]), rng, 10)
        dark_body = True
    else:
        body = _jit(rng.choice([(40, 40, 190), (160, 80, 30), (60, 140, 50), (60, 200, 230), (150, 60, 130)]), rng, 20)
        dark_body = sum(body) < 380
    mono = (240, 240, 240) if dark_body else (20, 20, 20)
    if rng.random() < 0.6:
        pips = [_jit(mono, rng, 10)] * 7
    else:
        palette = [(200, 60, 30), (40, 40, 200), (40, 150, 40), (20, 150, 220), (150, 40, 150), (30, 30, 30),
                   (200, 150, 20), (90, 60, 30), (230, 230, 230) if dark_body else (60, 60, 60)]
        pips = [_jit(rng.choice(palette), rng, 20) for _ in range(7)]
    line = _jit(mono, rng, 30) if rng.random() < 0.8 else _jit(body, rng, 40)
    pin = None
    if rng.random() < 0.45:
        pin = _jit(rng.choice([(60, 170, 210), (190, 190, 190), (80, 120, 160)]), rng, 15)
    return Style(
        body=body, pip_colors=pips, line=line, pin=pin,
        corner=rng.uniform(0.04, 0.16), pip_r=rng.uniform(0.075, 0.115), pip_off=rng.uniform(0.24, 0.30),
        line_w=rng.uniform(0.02, 0.05), border=rng.uniform(0.0, 0.04), thickness=rng.uniform(0.22, 0.5),
        six_across=rng.random() < 0.12, seed=rng.randrange(1 << 30),
        back=_jit(body, rng, 6) if rng.random() < 0.6 else _jit((rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)), rng, 0),
    )


def _rounded(img, x0, y0, x1, y1, r, color):
    r = int(max(1, r))
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1, cv2.LINE_AA)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def tile_patch(a: int | None, b: int | None, style: Style, ppu: int) -> np.ndarray:
    """Premultiplied float32 BGRA patch, 2*ppu wide, ppu high. a is the left half.
    a=None draws a face-down tile."""
    s = 2  # supersample
    P = ppu * s
    w, h = 2 * P, P
    rng = random.Random(style.seed * 31 + (a if a is not None else 9) * 7 + (b if b is not None else 9))
    face_down = a is None
    body = style.back if face_down else style.body
    img = np.zeros((h, w, 3), np.uint8)
    alpha = np.zeros((h, w), np.uint8)
    r = style.corner * P
    _rounded(alpha, 0, 0, w - 1, h - 1, r, 255)
    if style.border > 0.005:
        edge = tuple(int(c * 0.72) for c in body)
        _rounded(img, 0, 0, w - 1, h - 1, r, edge)
        bw = int(style.border * P)
        _rounded(img, bw, bw, w - 1 - bw, h - 1 - bw, max(1, r - bw), body)
    else:
        img[:] = body
    if not face_down:
        lw = max(1, int(style.line_w * P))
        cv2.line(img, (P, int(0.13 * P)), (P, int(0.87 * P)), style.line, lw, cv2.LINE_AA)
        if style.pin is not None:
            pr = int(0.075 * P)
            cv2.circle(img, (P, P // 2), pr, style.pin, -1, cv2.LINE_AA)
            cv2.circle(img, (P - pr // 3, P // 2 - pr // 3), max(1, pr // 3), tuple(min(255, c + 60) for c in style.pin), -1, cv2.LINE_AA)
        for value, cx in ((a, P // 2), (b, P + P // 2)):
            pts = PIP_LAYOUT[value]
            flip = rng.random() < 0.5
            across = style.six_across
            for gx, gy in pts:
                if value == 6 and not across:
                    gx, gy = gx, gy  # rows of three run along the long axis
                elif value == 6:
                    gx, gy = gy, gx
                if value in (2, 3) and flip:
                    gx = -gx
                x = int(cx + gx * style.pip_off * P)
                y = int(P // 2 + gy * style.pip_off * P)
                col = style.pip_colors[value]
                pr = int(style.pip_r * P)
                cv2.circle(img, (x, y), pr, col, -1, cv2.LINE_AA)
                # concave shading
                shade = tuple(int(c * 0.6) for c in col)
                cv2.ellipse(img, (x, y), (pr, pr), 0, 200, 290, shade, max(1, pr // 5), cv2.LINE_AA)
    img = cv2.resize(img, (2 * ppu, ppu), interpolation=cv2.INTER_AREA).astype(np.float32)
    alpha = cv2.resize(alpha, (2 * ppu, ppu), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    tex = np.random.default_rng(style.seed % 9973).normal(0, 2.0, img.shape[:2]).astype(np.float32)
    img += tex[..., None]
    out = np.dstack([np.clip(img, 0, 255) * alpha[..., None], alpha])
    return out


# ---------------------------------------------------------------- camera

@dataclass
class Camera:
    P: np.ndarray  # 3x4, table units -> output pixels
    Rz: np.ndarray  # third row of [R|t], for depth sorting

    def project(self, pts_xy, z=0.0) -> np.ndarray:
        pts = np.asarray(pts_xy, np.float64).reshape(-1, 2)
        X = np.column_stack([pts, np.full(len(pts), z), np.ones(len(pts))])
        q = X @ self.P.T
        return q[:, :2] / q[:, 2:3]

    def homography(self, z=0.0) -> np.ndarray:
        return np.column_stack([self.P[:, 0], self.P[:, 1], self.P[:, 2] * z + self.P[:, 3]])

    def depth(self, x, y) -> float:
        return float(self.Rz[0] * x + self.Rz[1] * y + self.Rz[3])


def make_camera(rng: random.Random, pts_xy: np.ndarray, pitch_deg: float | None = None,
                fill: float | None = None, max_tile_px: float = 190.0) -> Camera:
    pts = np.asarray(pts_xy, np.float64)
    target = np.array([*(pts.min(0) + pts.max(0)) / 2, 0.0])
    theta = math.radians(pitch_deg if pitch_deg is not None else rng.triangular(0, 58, 28))
    phi = rng.uniform(0, 2 * math.pi)
    roll = math.radians(rng.uniform(-8, 8))
    f = OUT_W / 2 / math.tan(math.radians(rng.uniform(55, 75)) / 2)
    fill = fill if fill is not None else rng.uniform(0.45, 0.9)
    h = np.array([math.cos(phi), math.sin(phi), 0.0])
    zax = np.array([0.0, 0.0, 1.0])
    fwd = -(math.sin(theta) * h + math.cos(theta) * zax)
    up = -math.cos(theta) * h + math.sin(theta) * zax
    right = np.cross(fwd, up)
    R = np.stack([right, -up, fwd])
    cr, sr = math.cos(roll), math.sin(roll)
    A = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]])
    K = np.diag([f, f, 1.0])

    def build(d):
        C = target - fwd * d
        Rt = np.column_stack([R, -R @ C])
        return A @ K @ Rt, Rt

    def proj(P):
        X = np.column_stack([pts, np.zeros(len(pts)), np.ones(len(pts))])
        q = X @ P.T
        return q[:, :2] / q[:, 2:3]

    d = 30.0
    for _ in range(8):
        P, _ = build(d)
        uv = proj(P)
        ext = uv.max(0) - uv.min(0)
        d *= max(ext[0] / (OUT_W * fill), ext[1] / (OUT_H * fill))
    d = max(d, f / max_tile_px)
    P, Rt = build(d)
    uv = proj(P)
    lo, hi = uv.min(0), uv.max(0)
    slack = np.maximum(0, (np.array([OUT_W, OUT_H]) * 0.94 - (hi - lo)) / 2)
    shift = np.array([OUT_W, OUT_H]) / 2 - (lo + hi) / 2 + np.array([rng.uniform(-1, 1), rng.uniform(-1, 1)]) * slack
    T = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1.0]])
    return Camera(T @ P, Rt[2])


# ---------------------------------------------------------------- background

def _noise(h, w, scale, nrng):
    small = nrng.normal(0, 1, (max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def random_background(rng: random.Random) -> np.ndarray:
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    h, w = OUT_H, OUT_W
    kind = rng.choice(["solid", "solid", "wood", "wood", "cloth", "cloth", "pattern"])
    base_choices = [(40, 110, 40), (60, 140, 70), (30, 80, 140), (60, 110, 170), (90, 140, 190), (230, 230, 230),
                    (200, 205, 210), (40, 40, 40), (120, 60, 30), (50, 50, 160), (170, 170, 120), (250, 250, 250),
                    (20, 60, 90), (150, 190, 215)]
    base = np.array(_jit(rng.choice(base_choices), rng, 25), np.float32)
    img = np.ones((h, w, 3), np.float32) * base
    if kind == "wood":
        grain = cv2.resize(nrng.normal(0, 1, (h // 4, 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        grain += 0.5 * cv2.resize(nrng.normal(0, 1, (h, 24)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        img += grain[..., None] * rng.uniform(6, 22)
        if rng.random() < 0.5:  # plank seams
            for y in range(rng.randint(40, 200), h, rng.randint(120, 320)):
                cv2.line(img, (0, y), (w, y), tuple(float(c) * 0.6 for c in base), rng.randint(1, 3))
    elif kind == "cloth":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        p = rng.uniform(2.5, 7)
        img += (np.sin(xx * 2 * math.pi / p) * np.sin(yy * 2 * math.pi / p))[..., None] * rng.uniform(3, 12)
    elif kind == "pattern":
        other = np.array(_jit(rng.choice(base_choices), rng, 25), np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        p = rng.uniform(30, 140)
        mode = rng.choice(["check", "stripe", "dots"])
        if mode == "check":
            m = ((xx // p + yy // p) % 2).astype(np.float32)
        elif mode == "stripe":
            m = ((xx + yy * rng.uniform(-1, 1)) // p % 2).astype(np.float32)
        else:
            m = (((xx % p - p / 2) ** 2 + (yy % p - p / 2) ** 2) < (p * rng.uniform(0.15, 0.3)) ** 2).astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), 1.0)
        img = img * (1 - m[..., None]) + other * m[..., None]
    img += _noise(h, w, 64, nrng)[..., None] * rng.uniform(2, 10)
    img += nrng.normal(0, rng.uniform(1, 5), (h, w, 1)).astype(np.float32)
    if kind != "solid" or rng.random() < 0.3:
        ang = rng.uniform(0, 360)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, rng.uniform(1.0, 1.6))
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.clip(img, 0, 255)


# ---------------------------------------------------------------- scene

@dataclass
class Scene:
    style: Style
    camera: Camera
    background: np.ndarray
    shadow_vec: tuple
    shadow_strength: float
    shadow_blur: float
    extras: list = field(default_factory=list)  # face-down tiles: (cx, cy, angle)
    clutter: list = field(default_factory=list)  # (kind, params) drawn on the background
    photo_seed: int = 0
    clean: bool = False


def _all_corners(placed):
    return np.array([c for p in placed for c in p.corners()], np.float64)


def make_scene(rng: random.Random, placed: list[Placed], clean: bool = False, pitch_deg: float | None = None,
               max_tile_px: float | None = None) -> Scene:
    pts = _all_corners(placed) if placed else np.array([[-3, -2], [3, 2.0]])
    cam = make_camera(rng, pts, pitch_deg=pitch_deg, **({"max_tile_px": max_tile_px} if max_tile_px else {}))
    ang = rng.uniform(0, 2 * math.pi)
    ln = rng.uniform(0.03, 0.3)
    scene = Scene(
        style=random_style(rng), camera=cam, background=random_background(rng),
        shadow_vec=(ln * math.cos(ang), ln * math.sin(ang)),
        shadow_strength=rng.uniform(0.15, 0.6), shadow_blur=rng.uniform(1.5, 7.0),
        photo_seed=rng.randrange(1 << 30), clean=clean,
    )
    # face-down tiles away from the chain
    if rng.random() < 0.45:
        lo, hi = pts.min(0) - 5, pts.max(0) + 5
        centres = np.array([[p.cx, p.cy] for p in placed]) if placed else np.zeros((0, 2))
        for _ in range(rng.randint(1, 8)):
            c = np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])])
            taken = np.vstack([centres] + [np.array([[e[0], e[1]]]) for e in scene.extras]) if len(centres) or scene.extras else np.zeros((0, 2))
            if len(taken) and np.min(np.linalg.norm(taken - c, axis=1)) < 4.2:
                continue
            scene.extras.append((float(c[0]), float(c[1]), rng.uniform(0, math.pi)))
    # clutter on the table, kept clear of the tiles in image space
    if rng.random() < 0.5:
        uv = cam.project(pts)
        for _ in range(rng.randint(1, 4)):
            x, y = rng.uniform(0, OUT_W), rng.uniform(0, OUT_H)
            rad = rng.uniform(30, 120)
            if np.min(np.linalg.norm(uv - (x, y), axis=1)) < rad + 60:
                continue
            col = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            scene.clutter.append((rng.choice(["circle", "rect"]), x, y, rad, rng.uniform(0, 180), col))
    return scene


def _fill_poly(img, pts, color):
    cv2.fillConvexPoly(img, np.round(pts * 16).astype(np.int32), color, cv2.LINE_AA, shift=4)


def _draw_hand(img, target, rng):
    h, w = img.shape[:2]
    side = rng.choice(["l", "r", "t", "b"])
    start = {"l": (-40, rng.uniform(0, h)), "r": (w + 40, rng.uniform(0, h)),
             "t": (rng.uniform(0, w), -40), "b": (rng.uniform(0, w), h + 40)}[side]
    skin = rng.choice([(140, 170, 220), (120, 150, 200), (90, 120, 170), (60, 85, 130), (160, 190, 235)])
    layer = img.copy()
    start = np.array(start, np.float64)
    target = np.array(target, np.float64)
    d = (target - start) / (np.linalg.norm(target - start) + 1e-6)
    n = np.array([-d[1], d[0]])
    arm_w = rng.uniform(70, 120)
    cv2.line(layer, tuple(start.astype(int)), tuple((target - d * 60).astype(int)), skin, int(arm_w), cv2.LINE_AA)
    cv2.circle(layer, tuple((target - d * 50).astype(int)), int(arm_w * 0.62), skin, -1, cv2.LINE_AA)
    for k in range(-2, 2):
        base = target - d * 40 + n * (k + 0.5) * arm_w * 0.27
        tip = base + d * rng.uniform(50, 85)
        cv2.line(layer, tuple(base.astype(int)), tuple(tip.astype(int)), skin, int(arm_w * 0.22), cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), 1.2)
    return layer


def render(scene: Scene, placed: list[Placed], rng: random.Random, hand_at: tuple | None = None,
           hand_rng: random.Random | None = None):
    """Returns (bgr uint8 image, labels). labels: dicts with quad (4x2 px, order as
    Placed.corners(): a-end corners first and last), a, b."""
    cam, st = scene.camera, scene.style
    img = scene.background.copy()
    for kind, x, y, rad, ang, col in scene.clutter:
        if kind == "circle":
            cv2.circle(img, (int(x), int(y)), int(rad), col, -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), int(rad * 0.8), tuple(c * 0.8 for c in col), 3, cv2.LINE_AA)
        else:
            box = cv2.boxPoints(((x, y), (rad * 2, rad * 1.1), ang))
            cv2.fillConvexPoly(img, box.astype(np.int32), col, cv2.LINE_AA)

    items = [(p, p.a, p.b) for p in placed]
    items += [(Placed(0, 0, cx, cy, ang), None, None) for cx, cy, ang in scene.extras]

    # shadows
    shadow = np.zeros((OUT_H, OUT_W), np.float32)
    sv = np.array(scene.shadow_vec) * (1 + st.thickness)
    for p, _, _ in items:
        base = np.array(p.corners())
        pts = cam.project(np.vstack([base, base + sv])).astype(np.float32)
        hull = cv2.convexHull(pts).reshape(-1, 2)
        _fill_poly(shadow, hull, 1.0)
    shadow = cv2.GaussianBlur(shadow, (0, 0), scene.shadow_blur)
    img *= (1 - scene.shadow_strength * shadow)[..., None]

    # tiles, far to near
    items.sort(key=lambda it: -cam.depth(it[0].cx, it[0].cy))
    Hz = cam.homography(st.thickness)
    labels = []
    for p, a, b in items:
        base = np.array(p.corners())
        bottom = cam.project(base, 0.0)
        top = cam.project(base, st.thickness)
        body = st.back if a is None else st.body
        side_col = tuple(float(c) * 0.72 for c in body)
        hull = cv2.convexHull(np.vstack([bottom, top]).astype(np.float32)).reshape(-1, 2)
        _fill_poly(img, hull, side_col)
        width_px = float(np.linalg.norm(top[0] - top[3]) + np.linalg.norm(top[1] - top[2])) / 2
        length_px = float(np.linalg.norm(top[0] - top[1]) + np.linalg.norm(top[3] - top[2])) / 4
        ppu = int(min(256, max(40, 1.4 * max(width_px, length_px))))
        patch = tile_patch(a, b, st, ppu)
        ux, uy = p.axis
        vx, vy = -uy, ux
        M = np.array([
            [ux / ppu, vx / ppu, p.cx - ux - 0.5 * vx],
            [uy / ppu, vy / ppu, p.cy - uy - 0.5 * vy],
            [0, 0, 1.0],
        ])
        x0, y0 = np.floor(top.min(0) - 2).astype(int)
        x1, y1 = np.ceil(top.max(0) + 2).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(OUT_W, x1), min(OUT_H, y1)
        if x1 > x0 and y1 > y0:
            T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
            layer = cv2.warpPerspective(patch, T @ Hz @ M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
            roi = img[y0:y1, x0:x1]
            roi *= (1 - layer[..., 3:4])
            roi += layer[..., :3]
        if a is not None:
            labels.append({"quad": top.tolist(), "a": a, "b": b})

    img = np.clip(img, 0, 255)
    if hand_at is not None:
        img = _draw_hand(img, hand_at, hand_rng or rng).astype(np.float32)
    if not scene.clean:
        img = _photo(img, rng)
    return np.clip(img, 0, 255).astype(np.uint8), labels


def _photo(img, rng: random.Random):
    """Lighting and camera imperfections."""
    h, w = img.shape[:2]
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    ramp = ((xx - w / 2) * math.cos(ang) + (yy - h / 2) * math.sin(ang)) / (w / 2)
    img = img * (1 + rng.uniform(0, 0.35) * ramp)[..., None]
    if rng.random() < 0.35:  # glare
        g = np.zeros((h, w), np.float32)
        cv2.ellipse(g, (rng.randint(0, w), rng.randint(0, h)), (rng.randint(60, 300), rng.randint(40, 200)),
                    rng.uniform(0, 180), 0, 360, 1.0, -1)
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(30, 80))
        img = img + g[..., None] * rng.uniform(20, 90)
    if rng.random() < 0.3:  # cast shadow band
        g = np.zeros((h, w), np.float32)
        pts = np.array([[rng.randint(-w, w), -10], [rng.randint(0, 2 * w), -10], [rng.randint(0, 2 * w), h + 10], [rng.randint(-w, w), h + 10]])
        cv2.fillPoly(g, [pts.astype(np.int32)], 1.0)
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(5, 40))
        img = img * (1 - g * rng.uniform(0.15, 0.5))[..., None]
    img = img * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32) * rng.uniform(0.6, 1.25)
    img = np.clip(img, 0, 255)
    img = 255.0 * (img / 255.0) ** rng.uniform(0.75, 1.35)
    sig = rng.choice([0, 0, rng.uniform(0.3, 1.0), rng.uniform(1.0, 2.2)])
    if sig > 0:
        img = cv2.GaussianBlur(img, (0, 0), sig)
    if rng.random() < 0.12:  # motion blur
        k = rng.randint(3, 9)
        kern = np.zeros((k, k), np.float32)
        kern[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kern = cv2.warpAffine(kern, M, (k, k))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
    img = img + nrng.normal(0, rng.uniform(0, 7), img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 95)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img.astype(np.float32)
