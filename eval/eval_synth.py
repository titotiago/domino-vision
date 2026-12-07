"""End-to-end accuracy on held-out synthetic boards.

Reports how often the app would speak (valid reading), how often what it says
is right, and how often it would say something wrong."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vision.pipeline import DominoReader, draw

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--detector")
ap.add_argument("--gt-boxes", action="store_true", help="use ground-truth tile boxes (tests the pip reader and chain logic alone)")
ap.add_argument("--save-failures", default="data/samples/failures")
a = ap.parse_args()

reader = DominoReader(*([a.detector] if a.detector else []))
metas = sorted(Path("data/synth/meta/test").glob("*.json"))[: a.n]
Path(a.save_failures).mkdir(parents=True, exist_ok=True)
total = spoke = right = wrong = raw_right = tiles_right = 0
saved = 0
for m in metas:
    meta = json.loads(m.read_text())
    if meta["ends"] is None:
        continue
    img = cv2.imread(str(Path("data/synth/images/test") / (m.stem + ".jpg")))
    if a.gt_boxes:
        res = reader.read_quads(img, [np.array(t["quad"], np.float32) for t in meta["tiles"]])
    else:
        res = reader.read(img)
    r = res.reading
    truth = tuple(meta["ends"])
    total += 1
    raw_right += r.ends == truth
    tiles_right += r.tiles == frozenset((min(t["a"], t["b"]), max(t["a"], t["b"])) for t in meta["tiles"])
    if r.valid:
        spoke += 1
        right += r.ends == truth
        wrong += r.ends != truth
    if (r.ends != truth or not r.valid) and saved < 40:
        saved += 1
        cv2.imwrite(f"{a.save_failures}/{m.stem}.jpg", draw(img, res, f"got {r.ends} truth {truth} {'SPOKEN' if r.valid else '; '.join(r.problems[:2])}"))
print(f"boards: {total}")
print(f"ends correct, ignoring the confidence check: {raw_right / total:.1%}")
print(f"every tile in the chain read correctly:      {tiles_right / total:.1%}")
print(f"would speak (reading passed all checks):     {spoke / total:.1%}")
print(f"  spoken and correct: {right / total:.1%}   spoken and WRONG: {wrong / total:.2%} ({wrong} boards)")
