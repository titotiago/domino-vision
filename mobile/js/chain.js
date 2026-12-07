// From detected tiles to the open ends of the chain. Pure geometry and game
// rules. A line-by-line port of vision/chain.py; keep the two in step.

export const ADJ = 1.5;      // halves closer than this (in tile-local units) touch
export const STRAY = 3.5;    // a tile farther than this from the chain is not part of the game
export const MIN_CONF = 0.85;
export const SIDE = 0.48;    // tolerance for "this half sits against the middle of that long side"

// A tile observation: {cx, cy, ux, uy, length, width, p0, p1}
// p0 / p1: 7 probabilities for the half at centre -/+ u * length / 4.

export function half(t, i) {
  const s = (i === 0 ? -1 : 1) * t.length / 4;
  return [t.cx + t.ux * s, t.cy + t.uy * s];
}

// Coordinates in the tile's own frame: one unit = half a tile length along the
// axis, one tile width across. Halves sit at (-0.5, 0) and (+0.5, 0).
function local(t, x, y) {
  const dx = x - t.cx, dy = y - t.cy;
  return [(dx * t.ux + dy * t.uy) / (t.length / 2), (-dx * t.uy + dy * t.ux) / t.width];
}

// Distance between two halves, averaged over both tiles' frames: [Chebyshev, Euclidean].
function halfGap(a, i, b, j) {
  let cheb = 0, eucl = 0;
  for (const [t, k, o, m] of [[a, i, b, j], [b, j, a, i]]) {
    const [lu, lv] = local(t, ...half(o, m));
    const own = k === 0 ? -0.5 : 0.5;
    cheb += Math.max(Math.abs(lu - own), Math.abs(lv));
    eucl += Math.hypot(lu - own, lv);
  }
  return [cheb / 2, eucl / 2];
}

// How well a half of `o` sits against the middle of `t`'s long side
// (0 = perfectly, i.e. `t` lies crosswise to `o`). Returns [error, half of o].
function sideFit(t, o) {
  let best = [9.0, 0];
  for (const h of [0, 1]) {
    const [lu, lv] = local(t, ...half(o, h));
    const e = Math.hypot(lu, Math.abs(lv) - 1.0);
    if (e < best[0]) best = [e, h];
  }
  return best;
}

function doubleProb(t) {
  let s = 0;
  for (let k = 0; k < 7; k++) s += t.p0[k] * t.p1[k];
  return s;
}

const key = (a, b) => a * 10000 + b;   // a < b

export function readBoard(obs) {
  const n = obs.length;
  const res = {
    ends: null, tiles: [], valid: false, confidence: 0, problems: [],
    endPoints: [], rawEnds: [], values: obs.map(() => [-1, -1]),
  };
  if (n === 0) {
    res.problems.push("no tiles");
    return res;
  }

  // tile-level adjacency, with the pair of halves that touch
  const edges = new Map();   // key(a, b) -> {a, b, i, j, eucl}
  const loose = Array.from({ length: n }, () => new Float64Array(n).fill(Infinity));
  for (let a = 0; a < n; a++) {
    for (let b = a + 1; b < n; b++) {
      let minCheb = Infinity, best = null;
      for (const i of [0, 1]) for (const j of [0, 1]) {
        const [cheb, eucl] = halfGap(obs[a], i, obs[b], j);
        if (cheb < minCheb) minCheb = cheb;
        if (best === null || eucl < best.eucl) best = { a, b, i, j, eucl };
      }
      loose[a][b] = loose[b][a] = minCheb;
      if (minCheb < ADJ) edges.set(key(a, b), best);
    }
  }

  // Three tiles that all "touch" each other: only two of the contacts are real.
  // Drop the loosest contact of each triangle.
  const byLooseness = [...edges.values()].sort((x, y) => y.eucl - x.eucl);
  for (const e of byLooseness) {
    for (let c = 0; c < n; c++) {
      if (c === e.a || c === e.b) continue;
      const ac = edges.get(key(Math.min(e.a, c), Math.max(e.a, c)));
      const bc = edges.get(key(Math.min(e.b, c), Math.max(e.b, c)));
      if (ac && bc && e.eucl > 1.2 * Math.max(ac.eucl, bc.eucl)) {
        edges.delete(key(e.a, e.b));
        break;
      }
    }
  }

  const nbrs = Array.from({ length: n }, () => []);
  for (const e of edges.values()) {
    nbrs[e.a].push(e.b);
    nbrs[e.b].push(e.a);
  }

  // connected components
  const comp = new Array(n).fill(-1);
  let comps = [];
  for (let s = 0; s < n; s++) {
    if (comp[s] >= 0) continue;
    const stack = [s], members = [];
    comp[s] = comps.length;
    while (stack.length) {
      const v = stack.pop();
      members.push(v);
      for (const w of nbrs[v]) {
        if (comp[w] < 0) {
          comp[w] = comps.length;
          stack.push(w);
        }
      }
    }
    comps.push(members);
  }
  comps = comps.map((m, idx) => ({ m, idx })).sort((x, y) => y.m.length - x.m.length || x.idx - y.idx).map((c) => c.m);
  const main = comps[0];
  const inMain = new Array(n).fill(false);
  for (const v of main) inMain[v] = true;
  if (comps.length > 1 && comps[1].length === main.length) res.problems.push("two chains of equal size");
  for (const other of comps.slice(1)) {
    let gap = Infinity;
    for (const a of main) for (const b of other) gap = Math.min(gap, loose[a][b]);
    if (gap < STRAY) {
      res.problems.push("tiles near the chain are not connected to it");
      break;
    }
  }

  if (main.some((v) => nbrs[v].length > 2)) res.problems.push("a tile has more than two neighbours");
  const tips = main.filter((v) => nbrs[v].length <= 1);
  if (main.length > 1 && tips.length !== 2) res.problems.push("chain does not have exactly two ends");

  // group halves that must show the same value
  const parent = new Map();
  const hk = (v, h) => v * 2 + h;
  for (const v of main) for (const h of [0, 1]) parent.set(hk(v, h), hk(v, h));
  const find = (x) => {
    while (parent.get(x) !== x) {
      parent.set(x, parent.get(parent.get(x)));
      x = parent.get(x);
    }
    return x;
  };
  const union = (x, y) => parent.set(find(x), find(y));

  // tile -> neighbour -> own half touching it (null = this tile lies crosswise)
  const touching = new Map(main.map((v) => [v, new Map()]));
  for (const { a, b, i, j } of edges.values()) {
    if (!inMain[a]) continue;
    const [ea, ha] = sideFit(obs[a], obs[b]);   // a crosswise, touched by b's half ha
    const [eb, hb] = sideFit(obs[b], obs[a]);
    // A tile lies crosswise only if it is a double; at a corner turn the
    // geometry alone can look similar, so the pips have the final say.
    const ca = ea < SIDE && doubleProb(obs[a]) > 0.3;
    const cb = eb < SIDE && doubleProb(obs[b]) > 0.3;
    let cross = null;
    if (ca && cb) cross = ea <= eb ? a : b;
    else if (ca) cross = a;
    else if (cb) cross = b;
    if (cross === a) {
      union(hk(a, 0), hk(a, 1));
      union(hk(a, 0), hk(b, ha));
      touching.get(a).set(b, null);
      touching.get(b).set(a, ha);
    } else if (cross === b) {
      union(hk(b, 0), hk(b, 1));
      union(hk(b, 0), hk(a, hb));
      touching.get(b).set(a, null);
      touching.get(a).set(b, hb);
    } else {
      union(hk(a, i), hk(b, j));
      touching.get(a).set(b, i);
      touching.get(b).set(a, j);
    }
  }

  const groups = new Map();
  for (const k of parent.keys()) {
    const r = find(k);
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r).push(k);
  }
  const probs = (k) => ((k & 1) === 0 ? obs[k >> 1].p0 : obs[k >> 1].p1);
  const value = new Map();
  let conf = 1.0;
  for (const members of groups.values()) {
    const logp = new Float64Array(7);
    for (const k of members) {
      const p = probs(k);
      for (let c = 0; c < 7; c++) logp[c] += Math.log(Math.min(1, Math.max(1e-6, p[c])));
    }
    const mx = Math.max(...logp);
    let sum = 0, best = 0;
    const post = Array.from(logp, (l) => Math.exp(l - mx));
    for (let c = 0; c < 7; c++) {
      sum += post[c];
      if (post[c] > post[best]) best = c;
    }
    conf = Math.min(conf, post[best] / sum);
    for (const k of members) {
      value.set(k, best);
      const p = probs(k);
      let am = 0;
      for (let c = 1; c < 7; c++) if (p[c] > p[am]) am = c;
      if (am !== best && p[am] > 0.9) res.problems.push("touching halves disagree");
    }
  }
  res.confidence = conf;
  if (conf < MIN_CONF) res.problems.push("unsure of a pip count");

  const tiles = [];
  for (const v of main) {
    const a = value.get(hk(v, 0)), b = value.get(hk(v, 1));
    res.values[v] = [a, b];
    tiles.push(Math.min(a, b) * 10 + Math.max(a, b));
  }
  if (new Set(tiles).size !== tiles.length) res.problems.push("the same tile appears twice");
  res.tiles = [...new Set(tiles)].sort((x, y) => x - y);   // each tile as low * 10 + high

  // open ends
  if (main.length === 1) {
    const v = main[0];
    res.rawEnds = [value.get(hk(v, 0)), value.get(hk(v, 1))];
    res.endPoints = [half(obs[v], 0), half(obs[v], 1)];
  } else {
    for (const v of tips) {
      if (!nbrs[v].length) continue;
      const own = touching.get(v).get(nbrs[v][0]);
      if (own === null || own === undefined) {
        res.rawEnds.push(value.get(hk(v, 0)));
        res.endPoints.push([obs[v].cx, obs[v].cy]);
      } else {
        res.rawEnds.push(value.get(hk(v, 1 - own)));
        res.endPoints.push(half(obs[v], 1 - own));
      }
    }
  }
  if (res.rawEnds.length === 2) res.ends = [...res.rawEnds].sort((x, y) => x - y);
  res.valid = res.ends !== null && res.problems.length === 0;
  return res;
}
