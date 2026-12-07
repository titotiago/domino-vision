"""Render a few sample boards into data/samples for a visual check."""
import random, sys, time
import cv2, numpy as np
from sim.game import random_game, open_ends
from sim.layout import layout_game
from sim.render import make_scene, render

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
t = time.time()
for i in range(n):
    rng = random.Random(100 + i)
    moves = random_game(rng)
    placed = layout_game(moves, rng)
    scene = make_scene(rng, placed)
    img, labels = render(scene, placed, rng)
    for l in labels:
        q = np.array(l["quad"]).astype(int)
        cv2.polylines(img, [q], True, (0, 255, 0), 1)
    cv2.putText(img, f"ends {open_ends(moves[:len(placed)])} tiles {len(placed)}", (20, 40), 0, 1, (0, 0, 255), 2)
    cv2.imwrite(f"data/samples/s{i}.jpg", img)
print("sec/img", (time.time() - t) / n)
