"""Choose which generated images the tile detector trains on.

The hard set holds three kinds of image, told apart by their number:
  h5000000-  cluttered backgrounds     h5500000-  low camera angles     h5900000-  far-away views (small tiles)
plus the original clean boards in data/synth."""
import argparse
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--clutter", type=int, default=2500)
ap.add_argument("--flat", type=int, default=1500)
ap.add_argument("--far", type=int, default=3500)
ap.add_argument("--clean", type=int, default=1000)
a = ap.parse_args()

root = Path("data/synth_hard").resolve()
rng = random.Random(0)
for split, frac in (("train", 1.0), ("val", 0.1)):
    files = sorted((root / "images" / split).glob("h*.jpg"))
    kinds = {"clutter": [], "flat": [], "far": []}
    for f in files:
        n = int(f.stem[1:]) % 1_000_000
        kinds["far" if n >= 900_000 else "flat" if n >= 500_000 else "clutter"].append(f)
    clean = sorted((Path("data/synth/images").resolve() / split).glob("*.jpg"))
    chosen = []
    for name, pool in (*kinds.items(), ("clean", clean)):
        k = min(len(pool), max(1, int(getattr(a, name) * frac)))
        chosen += rng.sample(pool, k)
        print(split, name, k, "of", len(pool))
    (root / f"{split}.txt").write_text("\n".join(str(f) for f in sorted(chosen)) + "\n")
