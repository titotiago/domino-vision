# Domino vision

A phone app that watches a domino game through the camera and speaks the two open
ends of the chain after each move, so a blind or low-vision player does not have to
ask the other players. Double-six set; speech in Brazilian Portuguese (English with `?lang=en`).

**Use it:** open https://titotiago.github.io/domino-vision/ in Safari on an iPhone,
tap the screen once to start, and point the camera at the table. Tap again to hear
the last announcement. *Share → Add to Home Screen* installs it; after the first
visit it works without internet. Pictures never leave the phone.

## How it works

1. A small detector (YOLO11n-OBB) finds every face-up tile and its angle.
2. Each tile is straightened and cut in two; a tiny network reads each half as 0–6.
3. `vision/chain.py` links touching tiles and finds the two open ends.
4. `vision/tracker.py` only speaks when the board is steady and consistent with the rules.

Both models were trained on generated pictures (`sim/`), with real photos used as
backgrounds and for checking. `mobile/` is the phone app: the same logic in JavaScript,
models run on the device with ONNX Runtime Web.

## Run it on a computer

```
uv sync
uv run pytest
uv run python demo/run.py --camera 0        # needs trained models in runs/
uv run python scripts/serve_mobile.py       # the phone app, on this computer
```

Training data and model checkpoints are not in the repository; `sim/make_dataset.py`,
`sim/make_hard_dataset.py` and the scripts in `train/` rebuild them. The exported models
the app uses are in `mobile/models/`.

## Limits

- The whole chain must be in view, and tiles should be at least about 40 pixels wide
  in a 1080p picture; farther than that, reading gets unreliable.
- Objects that look like a blank tile can occasionally be read as one.
- Only the standard two-ended game with a double-six set.

## Licence

AGPL-3.0-or-later (see `LICENSE`), because the tile detector is trained with
[Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL.
`mobile/ort/` contains ONNX Runtime Web (MIT).
