// Picture in, board reading out. Runs the two ONNX models and the chain logic.
// Works in the browser (onnxruntime-web) and in Node (onnxruntime-node): the
// caller passes the runtime and the two loaded sessions.

import { readBoard } from "./chain.js";

export const IMGSZ = 800;      // detector input side
export const CROP = 40;        // pip reader input side
export const CONF = 0.5;       // detector confidence threshold
export const NMS_IOU = 0.7;
const PAD = 1.08;              // crop margin around each half
const EDGE = 0.012;            // fraction of the shorter picture side
const SHAPE = [0.9, 4.5];      // believable length / width of a tile seen at an angle
const MIN_WIDTH = 0.021;       // narrower tiles (fraction of the shorter side) are too far to trust
const ZOOM_BELOW = 30;         // look closer when tiles are narrower than this, in detector pixels
const ZOOM = 1.6;              // ...by at least this factor

// ---- detector input: letterboxed RGB, 0..1, planar

// frame: {data: Uint8ClampedArray RGBA, width, height}
// rect: the part of the frame to use, [x0, y0, x1, y1] (default: all of it)
export function letterbox(frame, size = IMGSZ, rect = null) {
  const { data, width: fw } = frame;
  const [rx, ry, rx1, ry1] = rect || [0, 0, frame.width, frame.height];
  const w = rx1 - rx, h = ry1 - ry;
  const scale = size / Math.max(w, h);
  const nw = Math.round(w * scale), nh = Math.round(h * scale);
  const left = Math.floor((size - nw) / 2), top = Math.floor((size - nh) / 2);
  const plane = size * size;
  const out = new Float32Array(3 * plane).fill(114 / 255);
  // box-filter downscale (each output pixel averages the source pixels it covers)
  const x0s = new Int32Array(nw + 1), y0s = new Int32Array(nh + 1);
  for (let x = 0; x <= nw; x++) x0s[x] = Math.min(w, Math.round((x * w) / nw));
  for (let y = 0; y <= nh; y++) y0s[y] = Math.min(h, Math.round((y * h) / nh));
  for (let y = 0; y < nh; y++) {
    const ya = Math.min(h - 1, y0s[y]), yb = Math.min(h, Math.max(ya + 1, y0s[y + 1]));
    for (let x = 0; x < nw; x++) {
      const xa = Math.min(w - 1, x0s[x]), xb = Math.min(w, Math.max(xa + 1, x0s[x + 1]));
      let r = 0, g = 0, b = 0;
      for (let yy = ya; yy < yb; yy++) {
        let p = ((ry + yy) * fw + rx + xa) * 4;
        for (let xx = xa; xx < xb; xx++, p += 4) {
          r += data[p];
          g += data[p + 1];
          b += data[p + 2];
        }
      }
      const k = 1 / (255 * (xb - xa) * (yb - ya));
      const o = (top + y) * size + left + x;
      out[o] = r * k;
      out[plane + o] = g * k;
      out[2 * plane + o] = b * k;
    }
  }
  return { tensor: out, scale, left: left - rx * scale, top: top - ry * scale };
}

// ---- detector output: rotated boxes, non-maximum suppression

function covariance(b) {
  const a = (b.w * b.w) / 12, c = (b.h * b.h) / 12;
  const cos = Math.cos(b.r), sin = Math.sin(b.r);
  return [a * cos * cos + c * sin * sin, a * sin * sin + c * cos * cos, (a - c) * cos * sin];
}

// Overlap of two rotated boxes (the same "probabilistic IoU" the detector was trained with).
function probIou(p, q) {
  const eps = 1e-7;
  const [a1, b1, c1] = p.cov, [a2, b2, c2] = q.cov;
  const den = (a1 + a2) * (b1 + b2) - (c1 + c2) ** 2;
  const t1 = (((a1 + a2) * (p.y - q.y) ** 2 + (b1 + b2) * (p.x - q.x) ** 2) / (den + eps)) * 0.25;
  const t2 = (((c1 + c2) * (q.x - p.x) * (p.y - q.y)) / (den + eps)) * 0.5;
  const t3 = Math.log(den / (4 * Math.sqrt(Math.max(a1 * b1 - c1 * c1, 0) * Math.max(a2 * b2 - c2 * c2, 0)) + eps) + eps) * 0.5;
  const bd = Math.min(100, Math.max(eps, t1 + t2 + t3));
  return 1 - Math.sqrt(1 - Math.exp(-bd) + eps);
}

// raw: Float32Array of shape [6, n] (cx, cy, w, h, score, angle) in letterbox pixels.
export function decode(raw, n, lb) {
  const boxes = [];
  for (let i = 0; i < n; i++) {
    const score = raw[4 * n + i];
    if (score < CONF) continue;
    const b = {
      x: (raw[i] - lb.left) / lb.scale, y: (raw[n + i] - lb.top) / lb.scale,
      w: raw[2 * n + i] / lb.scale, h: raw[3 * n + i] / lb.scale, r: raw[5 * n + i], score,
    };
    b.cov = covariance(b);
    boxes.push(b);
  }
  return nms(boxes);
}

export function nms(boxes) {
  boxes = [...boxes].sort((p, q) => q.score - p.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every((k) => probIou(k, b) < NMS_IOU)) keep.push(b);
  }
  return keep;
}

// as a tile rectangle: u is the unit vector of the long axis
function toTile(b) {
  const cos = Math.cos(b.r), sin = Math.sin(b.r);
  return b.w >= b.h
    ? { cx: b.x, cy: b.y, ux: cos, uy: sin, length: b.w, width: b.h, score: b.score }
    : { cx: b.x, cy: b.y, ux: -sin, uy: cos, length: b.h, width: b.w, score: b.score };
}

function boxCorners(b) {
  const cos = Math.cos(b.r), sin = Math.sin(b.r);
  const ux = (cos * b.w) / 2, uy = (sin * b.w) / 2, vx = (-sin * b.h) / 2, vy = (cos * b.h) / 2;
  return [[b.x - ux - vx, b.y - uy - vy], [b.x + ux - vx, b.y + uy - vy], [b.x + ux + vx, b.y + uy + vy], [b.x - ux + vx, b.y - uy + vy]];
}

// True if the centre of box a lies inside box b.
function inside(a, b) {
  const dx = a.x - b.x, dy = a.y - b.y, cos = Math.cos(b.r), sin = Math.sin(b.r);
  return Math.abs(dx * cos + dy * sin) < b.w / 2 && Math.abs(-dx * sin + dy * cos) < b.h / 2;
}

const median = (v) => {
  const s = [...v].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

// Where to look again, more closely: a list of [x0, y0, x1, y1] crops in picture
// pixels, or null if the first look was close enough. Port of zoom_crops in vision/pipeline.py.
export function zoomCrops(boxes, w, h, imgsz = IMGSZ) {
  const scale = imgsz / Math.max(w, h);
  if (scale >= 1) return null;
  const limit = Math.max(w, h) / ZOOM;   // longest crop side that still gives the zoom
  let region, overlap;
  if (boxes.length === 0) {
    region = [0, 0, w, h];
    overlap = 0.25 * limit;
  } else {
    const width = median(boxes.map((b) => Math.min(b.w, b.h)));
    const length = median(boxes.map((b) => Math.max(b.w, b.h)));
    if (width * scale >= ZOOM_BELOW) return null;
    const pts = boxes.flatMap(boxCorners);
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const pad = 3.0 * length;            // room for tiles the first look missed
    region = [Math.max(0, Math.trunc(Math.min(...xs) - pad)), Math.max(0, Math.trunc(Math.min(...ys) - pad)),
              Math.min(w, Math.trunc(Math.max(...xs) + pad)), Math.min(h, Math.trunc(Math.max(...ys) + pad))];
    overlap = Math.max(0.2 * limit, 2.5 * length);
  }
  const spans = (a, b) => {
    if (b - a <= limit) return [[a, b]];
    const n = Math.ceil((b - a - overlap) / (limit - overlap));
    const step = (b - a - limit) / Math.max(n - 1, 1);
    return Array.from({ length: n }, (_, i) => [Math.trunc(a + i * step), Math.trunc(a + i * step + limit)]);
  };
  const crops = [];
  for (const [ya, yb] of spans(region[1], region[3])) for (const [xa, xb] of spans(region[0], region[2])) crops.push([xa, ya, xb, yb]);
  return crops;
}

// True if the outline reaches a side of the crop that is not a side of the picture.
function touchesInnerSide(b, [x0, y0, x1, y1], w, h, m = 3) {
  const c = boxCorners(b), xs = c.map((p) => p[0]), ys = c.map((p) => p[1]);
  return (x0 > 0 && Math.min(...xs) < x0 + m) || (x1 < w && Math.max(...xs) > x1 - m) ||
         (y0 > 0 && Math.min(...ys) < y0 + m) || (y1 < h && Math.max(...ys) > y1 - m);
}

export function corners(t) {
  const lx = (t.ux * t.length) / 2, ly = (t.uy * t.length) / 2;
  const wx = (-t.uy * t.width) / 2, wy = (t.ux * t.width) / 2;
  return [
    [t.cx - lx - wx, t.cy - ly - wy], [t.cx + lx - wx, t.cy + ly - wy],
    [t.cx + lx + wx, t.cy + ly + wy], [t.cx - lx + wx, t.cy - ly + wy],
  ];
}

// ---- pip reader input: two straightened crops per tile, BGR planar, 0..255

function sample(frame, x, y, out, o, plane) {
  const { data, width: w, height: h } = frame;
  x = Math.min(w - 1, Math.max(0, x));
  y = Math.min(h - 1, Math.max(0, y));
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const p00 = (y0 * w + x0) * 4, p01 = (y0 * w + x1) * 4, p10 = (y1 * w + x0) * 4, p11 = (y1 * w + x1) * 4;
  for (let c = 0; c < 3; c++) {
    const v = (data[p00 + c] * (1 - fx) + data[p01 + c] * fx) * (1 - fy) + (data[p10 + c] * (1 - fx) + data[p11 + c] * fx) * fy;
    out[o + (2 - c) * plane] += v;   // RGB in, BGR out (the reader was trained on BGR)
  }
}

export function halfCrops(frame, tiles, size = CROP) {
  const plane = size * size;
  const out = new Float32Array(tiles.length * 2 * 3 * plane);
  tiles.forEach((t, ti) => {
    const vx = -t.uy, vy = t.ux;
    const a = (t.length / 4) * PAD, b = (t.width / 2) * PAD;
    // when a half is larger than the crop, average several samples per pixel
    const ss = Math.min(4, Math.max(1, Math.ceil((2 * Math.max(a, b)) / size)));
    [-1, 1].forEach((sgn, hi) => {
      const hx = t.cx + (sgn * t.ux * t.length) / 4, hy = t.cy + (sgn * t.uy * t.length) / 4;
      const base = (ti * 2 + hi) * 3 * plane;
      for (let j = 0; j < size; j++) {
        for (let i = 0; i < size; i++) {
          const o = base + j * size + i;
          for (let sj = 0; sj < ss; sj++) {
            for (let si = 0; si < ss; si++) {
              const u = ((i + (si + 0.5) / ss) / size) * 2 - 1, v = ((j + (sj + 0.5) / ss) / size) * 2 - 1;
              sample(frame, hx + u * a * t.ux + v * b * vx - 0.5, hy + u * a * t.uy + v * b * vy - 0.5, out, o, plane);
            }
          }
          if (ss > 1) {
            const k = 1 / (ss * ss);
            out[o] *= k;
            out[o + plane] *= k;
            out[o + 2 * plane] *= k;
          }
        }
      }
    });
  });
  return out;
}

// ---- checks that need the picture, not just the tiles

function pictureChecks(reading, obs, frame) {
  const { width: w, height: h } = frame;
  const m = EDGE * Math.min(w, h);
  const inChain = obs.filter((_, i) => reading.values[i][0] >= 0);
  if (inChain.some((t) => corners(t).some(([x, y]) => x < m || y < m || x > w - m || y > h - m))) {
    reading.problems.push("the chain reaches the edge of the picture");
  }
  if (inChain.some((t) => { const s = t.length / Math.max(t.width, 1e-6); return s < SHAPE[0] || s > SHAPE[1]; })) {
    reading.problems.push("a detected tile has an odd shape");
  }
  if (inChain.length) {
    const widths = inChain.map((t) => t.width).sort((x, y) => x - y);
    const mid = widths.length >> 1;
    const median = widths.length % 2 ? widths[mid] : (widths[mid - 1] + widths[mid]) / 2;
    if (median < MIN_WIDTH * Math.min(w, h)) reading.problems.push("the tiles are too far away");
  }
  reading.valid = reading.ends !== null && reading.problems.length === 0;
}

// ---- the whole pipeline

export class DominoReader {
  // ort: the onnxruntime module; tiles / halves: loaded InferenceSessions
  constructor(ort, tiles, halves) {
    this.ort = ort;
    this.tiles = tiles;
    this.halves = halves;
  }

  // detected boxes in a part of the frame (default: all of it), in frame pixels
  async _boxes(frame, rect = null) {
    const ort = this.ort;
    const lb = letterbox(frame, IMGSZ, rect);
    const det = await this.tiles.run({ [this.tiles.inputNames[0]]: new ort.Tensor("float32", lb.tensor, [1, 3, IMGSZ, IMGSZ]) });
    const out = det[this.tiles.outputNames[0]];
    return decode(out.data, out.dims[2], lb);
  }

  // The detector sees the picture shrunk, so far-away tiles become too small
  // for it. When the first look finds only small tiles, or nothing, look again
  // at closer crops of the picture.
  async detect(frame) {
    const { width: w, height: h } = frame;
    const first = await this._boxes(frame);
    const crops = zoomCrops(first, w, h);
    this.passes = 1 + (crops ? crops.length : 0);
    if (!crops) return first.map(toTile);
    let found = [];
    for (const crop of crops) {
      // a tile cut by the side of a crop shows up whole in the neighbouring crop
      found = found.concat((await this._boxes(frame, crop)).filter((b) => !touchesInnerSide(b, crop, w, h)));
    }
    // the closer look wins wherever it found a tile; a tile only the first look found is kept
    const close = nms(found);
    const extra = first.filter((b) => !close.some((c) => inside(b, c) || inside(c, b)));
    return [...close, ...extra].map(toTile);
  }

  async read(frame) {
    const ort = this.ort;
    const obs = await this.detect(frame);
    if (obs.length) {
      const crops = halfCrops(frame, obs);
      const res = await this.halves.run({ [this.halves.inputNames[0]]: new ort.Tensor("float32", crops, [obs.length * 2, 3, CROP, CROP]) });
      const probs = res[this.halves.outputNames[0]].data;
      obs.forEach((t, i) => {
        t.p0 = probs.slice(i * 14, i * 14 + 7);
        t.p1 = probs.slice(i * 14 + 7, i * 14 + 14);
      });
    }
    const reading = readBoard(obs);
    pictureChecks(reading, obs, frame);
    return { reading, obs };
  }
}
