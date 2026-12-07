"""Accuracy on real pictures with hand-checked labels (data/real/labels.json).

Each labelled video segment is a stretch of frames where the board is at rest
and its two open ends are known. Every picture is also replayed at smaller
sizes, as if the camera were farther away, to see how small the tiles can get.

  python eval/eval_real.py [--detector W] [--halves W] [--scales 1,0.7,0.5] [--step 3]"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import vision.pipeline as pipeline
from vision.pipeline import DominoReader

ap = argparse.ArgumentParser()
ap.add_argument("--detector")
ap.add_argument("--halves")
ap.add_argument("--step", type=int, default=3)
ap.add_argument("--scales", default="1,0.7,0.5,0.4,0.3,0.25")
ap.add_argument("--no-size-rule", action="store_true", help="switch off the 'tiles are too far away' rule")
a = ap.parse_args()

kw = {k: v for k, v in (("detector", a.detector), ("halves", a.halves)) if v}
reader = DominoReader(**kw)
if a.no_size_rule:
    pipeline.MIN_WIDTH = 0.0
scales = [float(s) for s in a.scales.split(",")]
root = Path("data/real")
labels = json.loads((root / "labels.json").read_text())


def shrink(frame, s):
    """The same picture with everything s times the size, centred, edges smeared outwards."""
    if s == 1:
        return frame
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    top, left = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    return cv2.copyMakeBorder(small, top, h - small.shape[0] - top, left, w - small.shape[1] - left, cv2.BORDER_REPLICATE)


rows = {s: dict(n=0, spoke=0, right=0, wrong=0, raw=0, widths=[]) for s in scales}


def score(frame, ends):
    for s in scales:
        res = reader.read(shrink(frame, s))
        r = rows[s]
        r["n"] += 1
        r["widths"] += [o.width for o in res.obs]
        got = tuple(res.reading.ends) if res.reading.ends else None
        r["raw"] += got == ends
        if res.reading.valid:
            r["spoke"] += 1
            r["right"] += got == ends
            r["wrong"] += got != ends


for v in labels["videos"]:
    cap = cv2.VideoCapture(str(root / v["file"]))
    for seg in v["segments"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, seg["first"])
        for i in range(seg["first"], seg["last"] + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if (i - seg["first"]) % a.step == 0:
                score(frame, tuple(seg["ends"]))
for p in labels["photos"]:
    img = cv2.imread(str(root / p["file"]))
    if img is not None:
        score(img, tuple(p["ends"]))

n = rows[scales[0]]["n"]
print(f"{n} labelled real pictures")
print(f"{'size':>5} {'tile width':>11} {'spoke':>8} {'spoke right':>12} {'spoke WRONG':>12} {'ends right, unchecked':>22}")
for s in scales:
    r = rows[s]
    w = float(np.median(r["widths"])) if r["widths"] else 0
    print(f"{s:>5} {w:>8.0f} px {r['spoke'] / n:>8.1%} {r['right'] / n:>12.1%} {r['wrong'] / n:>12.2%} {r['raw'] / n:>22.1%}")
