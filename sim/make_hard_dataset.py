"""Generate boards on hard backgrounds (real photos, clutter, look-alikes) and
pictures with no tiles at all, so the detector learns what is NOT a domino.

Photos come from data/real/coco/val2017, split by file order: the first 4000
feed training, the next 500 validation, the last 500 are never used here and
stay as an unseen false-alarm test."""
from __future__ import annotations

import argparse
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from sim.game import random_game
from sim.hard import harden
from sim.layout import layout_game
from sim.make_dataset import crops_with_labels
from sim.render import OUT_H, OUT_W, make_scene, render

ROOT = Path("data/synth_hard")
PHOTOS = Path("data/real/coco/val2017")
SPLITS = {"train": (0, 4000), "val": (4000, 4500), "unseen": (4500, 5000)}
# (has tiles, background mode)
KINDS = [(True, "photo")] * 30 + [(True, "clutter")] * 25 + [(True, "both")] * 15 + \
        [(False, "photo")] * 12 + [(False, "clutter")] * 8 + [(False, "both")] * 10


def photo_paths(split: str) -> list[str]:
    files = sorted(str(p) for p in PHOTOS.glob("*.jpg"))
    lo, hi = SPLITS[split]
    return files[lo:hi]


def make_hard_board(seed: int, paths: list[str], flat: float = 0.0, far: float = 0.0):
    """flat: share of boards seen from a low angle (camera 52-75 degrees off vertical),
    as from a phone propped at the edge of the table.
    far: share of boards seen from far away, so that a whole long game fits in
    the picture and each tile is small (18-48 px wide in the 1280 px image)."""
    rng = random.Random(seed)
    has_tiles, mode = rng.choice(KINDS)
    is_far, is_flat = rng.random() < far, rng.random() < flat
    if is_far:
        moves = random_game(rng, max_tiles=rng.randint(1, 28))
        placed = layout_game(moves, rng, half_extent=(rng.uniform(8, 16), rng.uniform(6, 11)))
    else:
        moves = random_game(rng, max_tiles=rng.randint(1, 12) if flat else None)
        placed = layout_game(moves, rng)
    if is_far or is_flat:
        has_tiles = has_tiles or rng.random() < 0.7
    scene = make_scene(rng, placed, pitch_deg=rng.uniform(52, 75) if is_flat else None,
                       # far and flat together would make the back tiles too small to see at all
                       max_tile_px=rng.uniform(30 if is_flat else 18, 48) if is_far else None)
    if not has_tiles:
        placed = []
        scene.extras = scene.extras if rng.random() < 0.3 else []
    harden(scene, placed, rng, paths, mode)
    return render(scene, placed, rng)


def _work(args):
    split, seed, flat, far = args
    img, labels = make_hard_board(seed, photo_paths(split), flat, far)
    name = f"h{seed:07d}"
    cv2.imwrite(str(ROOT / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(ROOT / "labels" / split / f"{name}.txt", "w") as f:
        for l in labels:
            q = np.array(l["quad"]) / (OUT_W, OUT_H)
            f.write("0 " + " ".join(f"{v:.6f}" for v in q.flatten()) + "\n")
    inside = [l for l in labels if 0 <= np.mean(l["quad"], 0)[0] < OUT_W and 0 <= np.mean(l["quad"], 0)[1] < OUT_H]
    crops, values = crops_with_labels(img, inside, random.Random(seed + 1))
    return np.array(crops, np.uint8).reshape(-1, 40, 40, 3), np.array(values, np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--old-train", type=int, default=2500, help="clean boards from data/synth kept in the training mix")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--flat", type=float, default=0.0, help="share of low-angle views in the images made by this run")
    ap.add_argument("--far", type=float, default=0.0, help="share of far-away views (small tiles) in the images made by this run")
    ap.add_argument("--tag", help="also save the half-tile crops of this run as halves_<tag>_<split>.npz")
    ap.add_argument("--seed-offset", type=int, default=0, help="add images to the set instead of rewriting the first ones")
    a = ap.parse_args()
    offsets = {"train": 5_000_000 + a.seed_offset, "val": 6_000_000 + a.seed_offset}
    for split, n in (("train", a.train), ("val", a.val)):
        for sub in ("images", "labels"):
            (ROOT / sub / split).mkdir(parents=True, exist_ok=True)
        with Pool(a.workers) as pool:
            out = pool.map(_work, [(split, offsets[split] + i, a.flat, a.far) for i in range(n)], chunksize=16)
        values = np.concatenate([o[1] for o in out])
        print(split, n, "images,", sum(len(o[1]) == 0 for o in out), "with no tiles,", len(values), "half crops")
        if a.tag:
            np.savez_compressed(ROOT / f"halves_{a.tag}_{split}.npz", crops=np.concatenate([o[0] for o in out]), values=values)
    old = Path("data/synth/images").resolve()
    lists = {
        "train": sorted((ROOT / "images/train").resolve().glob("*.jpg")) + sorted((old / "train").glob("*.jpg"))[: a.old_train],
        "val": sorted((ROOT / "images/val").resolve().glob("*.jpg")) + sorted((old / "val").glob("*.jpg"))[:200],
    }
    for split, files in lists.items():
        (ROOT / f"{split}.txt").write_text("\n".join(str(f) for f in files) + "\n")
    (ROOT / "dataset.yaml").write_text(
        f"path: {ROOT.resolve()}\ntrain: train.txt\nval: val.txt\nnames:\n  0: tile\n")


if __name__ == "__main__":
    main()
