"""Scripted synthetic game video: one tile per move, with a hand reaching in.
Writes the video and a JSON file with the true open ends for every frame."""
from __future__ import annotations

import argparse
import json
import random

import cv2
import numpy as np

from sim.game import open_ends, random_game
from sim.layout import layout_game
from sim.render import OUT_H, OUT_W, make_scene, render

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--tiles", type=int, default=12)
ap.add_argument("--fps", type=int, default=10)
ap.add_argument("--hold", type=float, default=1.6, help="seconds the board is left alone after each move")
ap.add_argument("--out", default="data/synth/game01.mp4")
a = ap.parse_args()

rng = random.Random(a.seed)
while True:
    moves = random_game(rng, a.tiles)
    placed = layout_game(moves, rng)
    if len(placed) == a.tiles:
        break
scene = make_scene(rng, placed, pitch_deg=rng.uniform(20, 40))
noise = np.random.default_rng(a.seed)
vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (OUT_W, OUT_H))
truth = []
hand_rng = random.Random(a.seed + 5)
for k in range(1, len(placed) + 1):
    new = placed[k - 1]
    at = scene.camera.project([(new.cx, new.cy)])[0]
    hand_seed = hand_rng.randrange(1 << 30)
    # the hand puts the tile down and lingers, covering it
    for f in range(int(a.fps * 0.6)):
        img, _ = render(scene, placed[:k], random.Random(scene.photo_seed), hand_at=tuple(at + noise.normal(0, 4, 2)),
                        hand_rng=random.Random(hand_seed))
        vw.write(np.clip(img + noise.normal(0, 2, img.shape), 0, 255).astype(np.uint8))
        truth.append({"move": k, "covered": True, "ends": list(open_ends(moves[:k]))})
    for f in range(int(a.fps * a.hold)):
        img, _ = render(scene, placed[:k], random.Random(scene.photo_seed))
        vw.write(np.clip(img + noise.normal(0, 2, img.shape), 0, 255).astype(np.uint8))
        truth.append({"move": k, "covered": False, "ends": list(open_ends(moves[:k]))})
vw.release()
json.dump({"fps": a.fps, "moves": [[m.tile, m.side] for m in moves], "frames": truth}, open(a.out.replace(".mp4", ".json"), "w"))
print("wrote", a.out, len(truth), "frames; ends per move:", [open_ends(moves[:k]) for k in range(1, len(placed) + 1)])
