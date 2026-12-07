"""Feed a recording to the JavaScript reader and keep the Python readings for comparison.

Usage: python mobile/test/dump_frames.py VIDEO PY_OUT.jsonl [STEP] [SIZE] | node mobile/test/parity.mjs > JS_OUT.jsonl
STEP: use every STEP-th frame. SIZE: shrink the picture (e.g. 0.5), as if the camera were farther away.
Writes each frame to stdout as raw RGBA, preceded by a 12-byte header (width, height, index)."""
import json
import struct
import sys

import cv2

sys.path.insert(0, ".")
from vision.pipeline import DominoReader  # noqa: E402

video, py_out = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
size = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0


def shrink(frame, s):
    if s == 1:
        return frame
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    top, left = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    return cv2.copyMakeBorder(small, top, h - small.shape[0] - top, left, w - small.shape[1] - left, cv2.BORDER_REPLICATE)


reader = DominoReader()
cap = cv2.VideoCapture(video)
i = 0
with open(py_out, "w") as f:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            frame = shrink(frame, size)
            r = reader.read(frame).reading
            f.write(json.dumps({"i": i, "valid": r.valid, "ends": list(r.ends) if r.ends else None,
                                "tiles": sorted(a * 10 + b for a, b in r.tiles), "n": len(r.values),
                                "problems": sorted(set(r.problems)), "conf": round(r.confidence, 3)}) + "\n")
            h, w = frame.shape[:2]
            sys.stdout.buffer.write(struct.pack("<III", w, h, i))
            sys.stdout.buffer.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA).tobytes())
        i += 1
