"""Domino reader demo.

  uv run python demo/run.py --image photo.jpg
  uv run python demo/run.py --video data/synth/game01.mp4
  uv run python demo/run.py --camera 0

Space repeats the last announcement, q quits. Add --no-window to run without a
display (announcements are printed), --mute to skip speech, --lang en for English.
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision.pipeline import DominoReader, draw  # noqa: E402
from vision.tracker import Tracker, phrase  # noqa: E402

VOICES = {"pt": "Luciana", "en": "Samantha"}


class Speaker:
    def __init__(self, lang: str, mute: bool):
        self.lang, self.mute, self.proc = lang, mute, None

    def say(self, text: str):
        print("SAY:", text, flush=True)
        if self.mute:
            return
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = subprocess.Popen(["say", "-v", VOICES[self.lang], text])

    def wait(self):
        if self.proc:
            self.proc.wait()


def cameras() -> list[str]:
    """Names of the cameras macOS sees right now (empty if that cannot be found out)."""
    try:
        out = subprocess.run(["system_profiler", "SPCameraDataType"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [l.strip().rstrip(":") for l in out.splitlines() if l.startswith("    ") and not l.startswith("     ") and l.strip().endswith(":")]


def wait_for_camera(index: int, seconds: int = 90) -> None:
    """A phone used as a camera comes and goes; wait for it instead of failing at once."""
    seen = cameras()
    if not seen or len(seen) > index:
        return
    print(f"Camera {index} is not connected. The Mac sees only: {', '.join(seen)}.")
    print(f"Waiting up to {seconds} s for it: unlock the iPhone and keep it next to the Mac, or plug it in.", flush=True)
    deadline = time.time() + seconds
    while time.time() < deadline:
        time.sleep(3)
        seen = cameras()
        if len(seen) > index:
            print(f"Found: {', '.join(seen)}", flush=True)
            time.sleep(2)   # give it a moment to start
            return
    sys.exit(f"Camera {index} did not appear. Use --camera 0 for the Mac's own camera.")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image")
    src.add_argument("--video")
    src.add_argument("--camera", type=int)
    ap.add_argument("--lang", choices=["pt", "en"], default="pt")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--save", help="write the annotated frames to this video (or image) file")
    ap.add_argument("--truth", help="JSON from sim/make_video.py; checks every announcement against it")
    a = ap.parse_args()

    reader = DominoReader()
    speaker = Speaker(a.lang, a.mute)

    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            sys.exit(f"cannot read {a.image}")
        res = reader.read(img)
        r = res.reading
        if r.valid:
            speaker.say(phrase(r.ends, a.lang))
        else:
            speaker.say("Não consigo ver bem a mesa" if a.lang == "pt" else "I can't see the board clearly")
            print("reasons:", "; ".join(r.problems))
        out = draw(img, res)
        if a.save:
            cv2.imwrite(a.save, out)
        if not a.no_window:
            cv2.imshow("domino", out)
            cv2.waitKey(0)
        speaker.wait()
        return

    if a.camera is not None:
        wait_for_camera(a.camera)
    cap = cv2.VideoCapture(a.video if a.video else a.camera)
    if not cap.isOpened():
        sys.exit("cannot open the video source")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    tracker = Tracker(*Tracker.rates_for(fps), lang=a.lang)
    frame_time, timed = None, 0   # measured seconds per processed frame (camera only)
    truth = json.load(open(a.truth))["frames"] if a.truth else None
    writer = raw_writer = None
    reasons: dict[str, int] = {}
    said, wrong, announced_moves, last_text, i = [], 0, set(), None, 0
    # stopping the demo any other way than 'q' must still close the recording properly
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        while True:
            ok, frame = cap.read()
            if not ok and a.camera is not None:
                # a phone used as a camera can take a few seconds to start sending frames
                deadline = time.time() + 8
                while not ok and time.time() < deadline:
                    time.sleep(0.2)
                    ok, frame = cap.read()
                if not ok:
                    print(f"camera {a.camera} opened but sent no picture (after {i} frames)")
            if not ok:
                break
            t0 = time.time()
            res = reader.read(frame)
            text = tracker.update(res.reading)
            if text:
                last_text = text
                speaker.say(text)
                if truth and tracker.accepted is not None and text == phrase(tracker.accepted.ends, a.lang):
                    t = truth[min(i, len(truth) - 1)]
                    good = tuple(t["ends"]) == tracker.accepted.ends
                    wrong += not good
                    announced_moves.add(t["move"])
                    print(f"  frame {i} move {t['move']}: {'correct' if good else 'WRONG, truth ' + str(t['ends'])}")
            now = "ok" if res.reading.valid else "; ".join(dict.fromkeys(res.reading.problems)) or "no reading"
            for r in (["ok"] if res.reading.valid else dict.fromkeys(res.reading.problems)):
                reasons[r] = reasons.get(r, 0) + 1
            out = draw(frame, res, f"{last_text or '...'}   [{now}]")
            if a.save:
                if writer is None:
                    four = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(a.save, four, fps, (out.shape[1], out.shape[0]))
                    if a.camera is not None:  # the untouched picture too, so a problem can be replayed exactly
                        raw_writer = cv2.VideoWriter(str(Path(a.save).with_suffix("")) + "_raw.mp4", four, fps, (frame.shape[1], frame.shape[0]))
                writer.write(out)
                if raw_writer:
                    raw_writer.write(frame)
            if not a.no_window:
                cv2.imshow("domino", out)
                key = cv2.waitKey(1 if a.camera is not None else int(1000 / fps)) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    speaker.say(tracker.repeat())
            i += 1
            if a.camera is not None:
                # a camera reports its own frame rate, but only the frames actually
                # processed count: keep the waits at their intended length in seconds
                timed += 1
                if timed > 3:   # the first frames include model start-up
                    dt = time.time() - t0
                    frame_time = dt if frame_time is None else frame_time * 0.9 + dt * 0.1
                    tracker.set_rates(*Tracker.rates_for(1 / max(frame_time, 1e-3)))
    except KeyboardInterrupt:
        pass
    finally:
        for w in (writer, raw_writer):
            if w:
                w.release()
        writer = None
        cap.release()
        if i and a.camera is not None:
            print(f"{i} frames. Share of frames by status:")
            for r, c in sorted(reasons.items(), key=lambda kv: -kv[1]):
                print(f"  {c / i:5.1%}  {r}")
    if writer:
        writer.release()
    if truth:
        moves = {t["move"] for t in truth}
        print(f"moves announced: {len(announced_moves)}/{len(moves)}; wrong announcements: {wrong}")
    speaker.wait()


if __name__ == "__main__":
    main()
