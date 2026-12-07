// Turns a stream of per-frame board readings into spoken announcements.
// A port of vision/tracker.py; keep the two in step.

export const NAMES = {
  pt: ["branco", "um", "dois", "três", "quatro", "cinco", "seis"],
  en: ["blank", "one", "two", "three", "four", "five", "six"],
};

export const TEXT = {
  pt: { unsure: "Não consigo ver bem a mesa", none: "Ainda não vi o jogo" },
  en: { unsure: "I can't see the board clearly", none: "I have not seen the board yet" },
};

export function phrase(ends, lang = "pt") {
  const n = NAMES[lang];
  return lang === "pt" ? `Pontas: ${n[ends[0]]} e ${n[ends[1]]}` : `Ends: ${n[ends[0]]} and ${n[ends[1]]}`;
}

const sameBoard = (x, y) =>
  x !== null && y !== null && x.ends[0] === y.ends[0] && x.ends[1] === y.ends[1] &&
  x.tiles.length === y.tiles.length && x.tiles.every((t, i) => t === y.tiles[i]);

const subset = (small, big) => small.every((t) => big.includes(t));

// True if `next` is `old` plus exactly one legally played tile.
function legalStep(old, next) {
  if (old === null) return false;
  const added = next.tiles.filter((t) => !old.tiles.includes(t));
  if (added.length !== 1 || !subset(old.tiles, next.tiles)) return false;
  const a = Math.floor(added[0] / 10), b = added[0] % 10;
  for (const [inner, outer] of [[a, b], [b, a]]) {
    for (const k of [0, 1]) {
      const e = [outer, old.ends[1 - k]].sort((x, y) => x - y);
      if (old.ends[k] === inner && e[0] === next.ends[0] && e[1] === next.ends[1]) return true;
    }
  }
  return false;
}

export class Tracker {
  constructor({ steadyFrames = 4, resyncFrames = 20, unsureFrames = 40, lang = "pt" } = {}) {
    this.lang = lang;
    this.accepted = null;      // {tiles: sorted [low*10+high], ends: [lo, hi]}
    this._candidate = null;
    this._count = 0;
    this._bad = 0;
    this._empty = 0;
    this._warned = false;
    this.setRates(steadyFrames, resyncFrames, unsureFrames);
  }

  // Frame counts depend on how fast the device processes frames, so the app
  // may update them as it measures its own speed.
  setRates(steadyFrames, resyncFrames, unsureFrames) {
    this.steadyFrames = steadyFrames;
    this.resyncFrames = resyncFrames;
    this.unsureFrames = unsureFrames;
    // the first reading has nothing to be checked against, so it must hold longer
    this.firstFrames = Math.max(steadyFrames, Math.floor(resyncFrames / 2));
    // tiles rarely leave the table: a smaller board is usually a hand in the way
    this.shrinkFrames = resyncFrames * 2;
    // an empty table for this long means the game was cleared: start afresh
    this.emptyFrames = Math.max(steadyFrames, Math.floor(resyncFrames / 2));
  }

  _framesNeeded(next) {
    const old = this.accepted;
    if (old === null) return this.firstFrames;
    if (legalStep(old, next)) return this.steadyFrames;
    if (next.tiles.length < old.tiles.length && subset(next.tiles, old.tiles)) {
      // the last tile taken back looks the same as a hand resting on it
      return legalStep(next, old) ? this.resyncFrames : this.shrinkFrames;
    }
    return this.resyncFrames;
  }

  // Feed one frame's reading. Returns text to speak, or null.
  update(reading) {
    if (!reading.valid && reading.values.length === 0) {   // nothing on the table at all
      this._candidate = null;
      this._count = 0;
      this._empty += 1;
      if (this._empty >= this.emptyFrames) {
        this.accepted = null;
        this._bad = 0;
        this._warned = false;
      }
      return null;
    }
    this._empty = 0;
    if (!reading.valid) {
      this._candidate = null;
      this._count = 0;
      this._bad += 1;
      if (this._bad >= this.unsureFrames && !this._warned) {
        this._warned = true;
        return TEXT[this.lang].unsure;
      }
      return null;
    }
    const cur = { tiles: reading.tiles, ends: reading.ends };
    const reset = () => {
      this._candidate = null;
      this._count = 0;
      this._bad = 0;
      this._warned = false;
    };
    if (sameBoard(cur, this.accepted)) {
      reset();
      return null;
    }
    if (sameBoard(cur, this._candidate)) this._count += 1;
    else {
      this._candidate = cur;
      this._count = 1;
    }
    if (this._count >= this._framesNeeded(cur)) {
      this.accepted = cur;
      reset();
      return phrase(cur.ends, this.lang);
    }
    return null;
  }

  repeat() {
    return this.accepted === null ? TEXT[this.lang].none : phrase(this.accepted.ends, this.lang);
  }
}
