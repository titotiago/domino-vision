// Reads raw RGBA frames from stdin (see dump_frames.py), runs the JavaScript
// reader on each and prints one JSON line per frame.
import * as ort from "onnxruntime-node";
import { DominoReader } from "../js/reader.js";
import { Tracker } from "../js/tracker.js";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const load = (name) => ort.InferenceSession.create(path.join(here, "../models", name));
const reader = new DominoReader(ort, await load("tiles.onnx"), await load("halves.onnx"));
const tracker = new Tracker({ steadyFrames: 6, resyncFrames: 37, unsureFrames: 75 });

let buf = Buffer.alloc(0);
const queue = [];
let ended = false, wake = null;
process.stdin.on("data", (d) => {
  buf = buf.length ? Buffer.concat([buf, d]) : d;
  while (buf.length >= 12) {
    const w = buf.readUInt32LE(0), h = buf.readUInt32LE(4), i = buf.readUInt32LE(8);
    const size = 12 + w * h * 4;
    if (buf.length < size) break;
    queue.push({ i, width: w, height: h, data: new Uint8ClampedArray(buf.subarray(12, size)) });
    buf = buf.subarray(size);
  }
  if (queue.length > 4) process.stdin.pause();
  wake?.();
});
process.stdin.on("end", () => { ended = true; wake?.(); });

let ms = 0, n = 0;
while (true) {
  if (!queue.length) {
    if (ended) break;
    process.stdin.resume();
    await new Promise((r) => (wake = r));
    continue;
  }
  const frame = queue.shift();
  const t0 = performance.now();
  const { reading } = await reader.read(frame);
  ms += performance.now() - t0; n++;
  const said = tracker.update(reading);
  console.log(JSON.stringify({
    i: frame.i, valid: reading.valid, ends: reading.ends, tiles: reading.tiles, n: reading.values.length,
    problems: [...new Set(reading.problems)].sort(), conf: Math.round(reading.confidence * 1000) / 1000, said,
  }));
}
console.error(`${n} frames, ${(ms / n).toFixed(1)} ms per frame`);
