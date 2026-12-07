"""Generate the synthetic dataset: board images with oriented-box labels (YOLO OBB
format), per-board ground truth, and straightened half-tile crops."""
from __future__ import annotations

import argparse
import json
import math
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from sim.game import open_ends, random_game
from sim.layout import layout_game
from sim.render import OUT_H, OUT_W, make_scene, render
from vision.halves import half_crops, rect_from_quad

ROOT = Path("data/synth")


def jittered_rect(rect, rng):
    cx, cy, ux, uy, length, width = rect
    ang = math.atan2(uy, ux) + rng.gauss(0, math.radians(2.5))
    return (cx + rng.gauss(0, 0.03) * width, cy + rng.gauss(0, 0.03) * width, math.cos(ang), math.sin(ang),
            length * rng.uniform(0.93, 1.08), width * rng.uniform(0.93, 1.08))


def crops_with_labels(img, labels, rng, copies=2):
    crops, values = [], []
    for l in labels:
        q = np.array(l["quad"])
        a_mid = (q[0] + q[3]) / 2
        rect = rect_from_quad(q)
        for _ in range(copies):
            r = jittered_rect(rect, rng)
            h0 = np.array([r[0] - r[2] * r[4] / 4, r[1] - r[3] * r[4] / 4])
            h1 = np.array([r[0] + r[2] * r[4] / 4, r[1] + r[3] * r[4] / 4])
            first_is_a = np.linalg.norm(h0 - a_mid) < np.linalg.norm(h1 - a_mid)
            c0, c1 = half_crops(img, r)
            crops += [c0, c1]
            values += [l["a"], l["b"]] if first_is_a else [l["b"], l["a"]]
    return crops, values


def make_board(seed: int, empty_rate: float = 0.03):
    rng = random.Random(seed)
    moves = random_game(rng)
    placed = layout_game(moves, rng)
    moves = moves[: len(placed)]
    if rng.random() < empty_rate:
        scene = make_scene(rng, placed)
        img, labels = render(scene, [], rng)
        return img, [], None
    scene = make_scene(rng, placed)
    img, labels = render(scene, placed, rng)
    return img, labels, open_ends(moves)


def _work(args):
    split, seed = args
    img, labels, ends = make_board(seed)
    name = f"{seed:07d}"
    cv2.imwrite(str(ROOT / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(ROOT / "labels" / split / f"{name}.txt", "w") as f:
        for l in labels:
            q = np.array(l["quad"]) / (OUT_W, OUT_H)
            f.write("0 " + " ".join(f"{v:.6f}" for v in q.flatten()) + "\n")
    with open(ROOT / "meta" / split / f"{name}.json", "w") as f:
        json.dump({"ends": ends, "tiles": labels}, f)
    crops, values = crops_with_labels(img, labels, random.Random(seed + 1))
    return np.array(crops, np.uint8).reshape(-1, 40, 40, 3), np.array(values, np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    offsets = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}
    for split, n in (("train", a.train), ("val", a.val), ("test", a.test)):
        for sub in ("images", "labels", "meta"):
            (ROOT / sub / split).mkdir(parents=True, exist_ok=True)
        with Pool(a.workers) as pool:
            out = pool.map(_work, [(split, offsets[split] + i) for i in range(n)], chunksize=16)
        crops = np.concatenate([o[0] for o in out])
        values = np.concatenate([o[1] for o in out])
        np.savez_compressed(ROOT / f"halves_{split}.npz", crops=crops, values=values)
        print(split, n, "boards,", len(values), "half crops", np.bincount(values, minlength=7))
    (ROOT / "dataset.yaml").write_text(
        f"path: {ROOT.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: tile\n")


if __name__ == "__main__":
    main()
