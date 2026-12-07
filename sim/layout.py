"""Lay a game out on a table plane. Unit = one tile width; a tile is 1 x 2."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .game import Move

MARGIN = 0.7  # minimum clearance between tiles that are not chain neighbours


@dataclass
class Placed:
    a: int        # value of the half at centre - axis * 0.5
    b: int        # value of the half at centre + axis * 0.5
    cx: float
    cy: float
    angle: float  # direction of the long axis, from the a-half to the b-half (radians)

    @property
    def axis(self) -> tuple[float, float]:
        return math.cos(self.angle), math.sin(self.angle)

    def corners(self) -> list[tuple[float, float]]:
        ux, uy = self.axis
        vx, vy = -uy, ux
        return [
            (self.cx + sx * ux + sy * 0.5 * vx, self.cy + sx * uy + sy * 0.5 * vy)
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]


def _rect(cx, cy, ux, uy):
    hx = abs(ux) * 1.0 + abs(uy) * 0.5
    hy = abs(uy) * 1.0 + abs(ux) * 0.5
    return (cx - hx, cy - hy, cx + hx, cy + hy)


def _clash(r, others, margin):
    for o in others:
        if r[0] - margin < o[2] and o[0] - margin < r[2] and r[1] - margin < o[3] and o[1] - margin < r[3]:
            return True
    return False


class _Arm:
    def __init__(self, head, direction, prev_index):
        self.head = head
        self.dir = direction
        self.prev = prev_index  # index of the tile this arm grows from


def layout_game(
    moves: list[Move],
    rng: random.Random,
    half_extent: tuple[float, float] | None = None,
    jitter: bool = True,
) -> list[Placed]:
    """Place tiles in play order. Returns one Placed per move actually laid;
    the list is shorter than `moves` if the table ran out of room."""
    if half_extent is None:
        half_extent = (rng.uniform(4.5, 11.0), rng.uniform(3.5, 8.0))
    ex, ey = half_extent
    gap = rng.uniform(0.02, 0.1)
    straight_bias = rng.uniform(0.75, 0.97)

    first = moves[0]
    placed: list[Placed] = []
    rects: list[tuple] = []
    if first.inner == first.outer:
        placed.append(Placed(first.inner, first.outer, 0.0, 0.0, math.pi / 2 * rng.choice((1, -1))))
        rects.append(_rect(0, 0, 0, 1))
        reach = 0.5
    else:
        placed.append(Placed(first.inner, first.outer, 0.0, 0.0, 0.0))
        rects.append(_rect(0, 0, 1, 0))
        reach = 1.0
    arms = {"L": _Arm((-reach, 0.0), (-1, 0), 0), "R": _Arm((reach, 0.0), (1, 0), 0)}

    for m in moves[1:]:
        arm = arms[m.side]
        dx, dy = arm.dir
        hx, hy = arm.head[0] + dx * gap, arm.head[1] + dy * gap
        double = m.inner == m.outer
        options = []  # (centre, axis, new_head, new_dir)
        if double:
            sign = rng.choice((1, -1))
            options.append(((hx + dx * 0.5, hy + dy * 0.5), (-dy * sign, dx * sign), (hx + dx, hy + dy), (dx, dy)))
        else:
            straight = ((hx + dx, hy + dy), (dx, dy), (hx + 2 * dx, hy + 2 * dy), (dx, dy))
            turns = []
            for s in (1, -1):
                tx, ty = -dy * s, dx * s
                turns.append((
                    (hx + dx * 0.5 + tx * 0.5, hy + dy * 0.5 + ty * 0.5),
                    (tx, ty),
                    (hx + dx * 0.5 + tx * 1.5, hy + dy * 0.5 + ty * 1.5),
                    (tx, ty),
                ))
            rng.shuffle(turns)
            options = [straight] + turns if rng.random() < straight_bias else turns + [straight]
        others = [r for i, r in enumerate(rects) if i != arm.prev]
        chosen = None
        for centre, axis, new_head, new_dir in options:
            r = _rect(centre[0], centre[1], axis[0], axis[1])
            if r[0] < -ex or r[2] > ex or r[1] < -ey or r[3] > ey:
                continue
            if _clash(r, others, MARGIN):
                continue
            chosen = (centre, axis, new_head, new_dir, r)
            break
        if chosen is None:
            break
        centre, axis, new_head, new_dir, r = chosen
        placed.append(Placed(m.inner, m.outer, centre[0], centre[1], math.atan2(axis[1], axis[0])))
        rects.append(r)
        arm.head, arm.dir, arm.prev = new_head, new_dir, len(placed) - 1

    if jitter:
        amount = rng.uniform(0.0, 1.0)
        for p in placed:
            p.cx += rng.gauss(0, 0.035 * amount)
            p.cy += rng.gauss(0, 0.035 * amount)
            p.angle += rng.gauss(0, math.radians(3.0) * amount)
    return placed
