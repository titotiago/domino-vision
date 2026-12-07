"""Random legal double-six domino games."""
from __future__ import annotations

import random
from dataclasses import dataclass

ALL_TILES: list[tuple[int, int]] = [(a, b) for a in range(7) for b in range(a, 7)]


@dataclass(frozen=True)
class Move:
    tile: tuple[int, int]  # canonical (low, high)
    side: str              # "S" (first tile), "L" or "R"
    inner: int             # value touching the chain (first tile: the left value)
    outer: int             # value that becomes the open end (first tile: the right value)


def random_game(rng: random.Random, max_tiles: int | None = None) -> list[Move]:
    """Play random legal moves until max_tiles are down or nothing fits."""
    if max_tiles is None:
        max_tiles = rng.randint(1, 22)
    pool = ALL_TILES[:]
    rng.shuffle(pool)
    first = pool.pop()
    a, b = first if rng.random() < 0.5 else first[::-1]
    moves = [Move(first, "S", a, b)]
    left, right = a, b
    while len(moves) < max_tiles:
        options = []
        for t in pool:
            for side, end in (("L", left), ("R", right)):
                if end in t:
                    options.append((t, side, end))
        if not options:
            break
        t, side, end = rng.choice(options)
        pool.remove(t)
        outer = t[1] if t[0] == end else t[0]
        moves.append(Move(t, side, end, outer))
        if side == "L":
            left = outer
        else:
            right = outer
    return moves


def open_ends(moves: list[Move]) -> tuple[int, int]:
    """The two open values of the chain, sorted."""
    left, right = moves[0].inner, moves[0].outer
    for m in moves[1:]:
        if m.side == "L":
            left = m.outer
        else:
            right = m.outer
    return tuple(sorted((left, right)))
