"""From detected tiles to the open ends of the chain.

Pure geometry and game rules; no image code here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

ADJ = 1.5        # halves closer than this (in tile-local units) touch
STRAY = 3.5      # a tile farther than this from the chain is not part of the game
MIN_CONF = 0.85
SIDE = 0.48      # tolerance for "this half sits against the middle of that long side"


@dataclass
class TileObs:
    cx: float
    cy: float
    ux: float      # unit vector of the long axis
    uy: float
    length: float  # long side, pixels
    width: float   # short side, pixels
    p0: np.ndarray  # 7 probabilities for the half at centre - u * length/4
    p1: np.ndarray  # same for the half at centre + u * length/4

    def half(self, i: int) -> tuple[float, float]:
        s = (-1 if i == 0 else 1) * self.length / 4
        return self.cx + self.ux * s, self.cy + self.uy * s

    def local(self, x: float, y: float) -> tuple[float, float]:
        """Coordinates in this tile's frame: one unit = half a tile length along
        the axis, one tile width across. Halves sit at (-0.5, 0) and (+0.5, 0)."""
        dx, dy = x - self.cx, y - self.cy
        return (dx * self.ux + dy * self.uy) / (self.length / 2), (-dx * self.uy + dy * self.ux) / self.width


@dataclass
class BoardReading:
    ends: tuple[int, int] | None = None      # sorted open values
    tiles: frozenset = frozenset()           # {(low, high)} in the chain
    valid: bool = False
    confidence: float = 0.0
    problems: list[str] = field(default_factory=list)
    end_points: list[tuple[float, float]] = field(default_factory=list)  # image position of each end, same order as raw_ends
    raw_ends: list[int] = field(default_factory=list)
    values: list[tuple[int, int]] = field(default_factory=list)  # per observed tile (half0, half1); (-1,-1) for strays


def _half_gap(a: TileObs, i: int, b: TileObs, j: int) -> tuple[float, float]:
    """Distance between two halves, averaged over both tiles' frames:
    (Chebyshev, Euclidean)."""
    cheb = eucl = 0.0
    for t, k, o, m in ((a, i, b, j), (b, j, a, i)):
        lu, lv = t.local(*o.half(m))
        own = -0.5 if k == 0 else 0.5
        cheb += max(abs(lu - own), abs(lv))
        eucl += math.hypot(lu - own, lv)
    return cheb / 2, eucl / 2


def _side_fit(t: TileObs, o: TileObs) -> tuple[float, int]:
    """How well a half of `o` sits against the middle of `t`'s long side
    (0 = perfectly, i.e. `t` lies crosswise to `o`). Returns (error, half of o)."""
    best = (9.0, 0)
    for h in (0, 1):
        lu, lv = t.local(*o.half(h))
        best = min(best, (math.hypot(lu, abs(lv) - 1.0), h))
    return best


def _double_prob(t: TileObs) -> float:
    return float(np.dot(t.p0, t.p1))


def read_board(obs: list[TileObs]) -> BoardReading:
    n = len(obs)
    res = BoardReading(values=[(-1, -1)] * n)
    if n == 0:
        res.problems.append("no tiles")
        return res

    # tile-level adjacency, with the pair of halves that touch
    edges: dict[tuple[int, int], tuple[int, int]] = {}
    loose = np.full((n, n), np.inf)
    for a in range(n):
        for b in range(a + 1, n):
            gaps = [(_half_gap(obs[a], i, obs[b], j), i, j) for i in (0, 1) for j in (0, 1)]
            loose[a, b] = loose[b, a] = min(g[0][0] for g in gaps)
            if loose[a, b] < ADJ:
                _, i, j = min(gaps, key=lambda g: g[0][1])
                edges[(a, b)] = (i, j)

    # Three tiles that all "touch" each other: only two of the contacts are real
    # (for example a tile played off the side of a double sits diagonally close
    # to the double's other neighbour). Drop the loosest contact of each triangle.
    eucl = {}
    for (a, b), (i, j) in edges.items():
        eucl[(a, b)] = _half_gap(obs[a], i, obs[b], j)[1]
    for a, b in sorted(edges, key=lambda e: -eucl[e]):
        for c in range(n):
            ac, bc = (min(a, c), max(a, c)), (min(b, c), max(b, c))
            if c not in (a, b) and ac in edges and bc in edges and eucl[(a, b)] > 1.2 * max(eucl[ac], eucl[bc]):
                del edges[(a, b)]
                break

    nbrs: dict[int, list[int]] = {i: [] for i in range(n)}
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)

    # connected components
    comp = [-1] * n
    comps: list[list[int]] = []
    for s in range(n):
        if comp[s] >= 0:
            continue
        stack, members = [s], []
        comp[s] = len(comps)
        while stack:
            v = stack.pop()
            members.append(v)
            for w in nbrs[v]:
                if comp[w] < 0:
                    comp[w] = len(comps)
                    stack.append(w)
        comps.append(members)
    comps.sort(key=len, reverse=True)
    main = comps[0]
    if len(comps) > 1 and len(comps[1]) == len(main):
        res.problems.append("two chains of equal size")
    for other in comps[1:]:
        gap = min(loose[a, b] for a in main for b in other)
        if gap < STRAY:
            res.problems.append("tiles near the chain are not connected to it")
            break

    deg = {v: len(nbrs[v]) for v in main}
    if any(d > 2 for d in deg.values()):
        res.problems.append("a tile has more than two neighbours")
    tips = [v for v in main if deg[v] <= 1]
    if len(main) > 1 and len(tips) != 2:
        res.problems.append("chain does not have exactly two ends")

    # group halves that must show the same value
    parent = {(v, h): (v, h) for v in main for h in (0, 1)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    touching: dict[int, dict[int, int | None]] = {v: {} for v in main}  # tile -> neighbour -> own half (None = crosswise)
    for (a, b), (i, j) in edges.items():
        if comp[a] != comp[main[0]]:
            continue
        ea, ha = _side_fit(obs[a], obs[b])   # a crosswise, touched by b's half ha
        eb, hb = _side_fit(obs[b], obs[a])
        # A tile lies crosswise only if it is a double; at a corner turn the
        # geometry alone can look similar, so the pips have the final say.
        ca = ea < SIDE and _double_prob(obs[a]) > 0.3
        cb = eb < SIDE and _double_prob(obs[b]) > 0.3
        cross = None
        if ca and cb:
            cross = a if ea <= eb else b
        elif ca:
            cross = a
        elif cb:
            cross = b
        if cross == a:
            union((a, 0), (a, 1))
            union((a, 0), (b, ha))
            touching[a][b], touching[b][a] = None, ha
        elif cross == b:
            union((b, 0), (b, 1))
            union((b, 0), (a, hb))
            touching[b][a], touching[a][b] = None, hb
        else:
            union((a, i), (b, j))
            touching[a][b], touching[b][a] = i, j

    groups: dict[tuple, list[tuple]] = {}
    for key in parent:
        groups.setdefault(find(key), []).append(key)
    value: dict[tuple, int] = {}
    conf = 1.0
    for members in groups.values():
        logp = np.zeros(7)
        for v, h in members:
            p = obs[v].p0 if h == 0 else obs[v].p1
            logp += np.log(np.clip(p, 1e-6, 1))
        post = np.exp(logp - logp.max())
        post /= post.sum()
        k = int(post.argmax())
        conf = min(conf, float(post[k]))
        for v, h in members:
            value[(v, h)] = k
            p = obs[v].p0 if h == 0 else obs[v].p1
            if int(p.argmax()) != k and float(p.max()) > 0.9:
                res.problems.append("touching halves disagree")
    res.confidence = conf
    if conf < MIN_CONF:
        res.problems.append("unsure of a pip count")

    tiles = []
    for v in main:
        a, b = value[(v, 0)], value[(v, 1)]
        res.values[v] = (a, b)
        tiles.append((min(a, b), max(a, b)))
    if len(set(tiles)) != len(tiles):
        res.problems.append("the same tile appears twice")
    res.tiles = frozenset(tiles)

    # open ends
    if len(main) == 1:
        v = main[0]
        res.raw_ends = [value[(v, 0)], value[(v, 1)]]
        res.end_points = [obs[v].half(0), obs[v].half(1)]
    else:
        for v in tips:
            if not nbrs[v]:
                continue
            own = touching[v].get(nbrs[v][0])
            if own is None:
                res.raw_ends.append(value[(v, 0)])
                res.end_points.append((obs[v].cx, obs[v].cy))
            else:
                res.raw_ends.append(value[(v, 1 - own)])
                res.end_points.append(obs[v].half(1 - own))
    if len(res.raw_ends) == 2:
        res.ends = tuple(sorted(res.raw_ends))
    res.valid = res.ends is not None and not res.problems
    return res


def obs_from_placed(placed, noise=None) -> list[TileObs]:
    """Perfect observations from simulator ground truth (for tests)."""
    out = []
    for p in placed:
        p0 = np.full(7, 1e-3)
        p1 = np.full(7, 1e-3)
        p0[p.a] = 1
        p1[p.b] = 1
        out.append(TileObs(p.cx * 100, p.cy * 100, math.cos(p.angle), math.sin(p.angle), 200, 100, p0 / p0.sum(), p1 / p1.sum()))
    return out
