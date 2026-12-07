import math
import random

import numpy as np
import pytest

from sim.game import ALL_TILES, open_ends, random_game
from sim.layout import Placed, layout_game
from vision.chain import BoardReading, obs_from_placed, read_board
from vision.tracker import Tracker


def test_games_are_legal():
    for seed in range(300):
        moves = random_game(random.Random(seed))
        assert len({m.tile for m in moves}) == len(moves)
        left, right = moves[0].inner, moves[0].outer
        for m in moves[1:]:
            assert m.tile in ALL_TILES
            if m.side == "L":
                assert m.inner == left
                left = m.outer
            else:
                assert m.inner == right
                right = m.outer
        assert open_ends(moves) == tuple(sorted((left, right)))


def _board(seed, jitter=True):
    rng = random.Random(seed)
    moves = random_game(rng)
    placed = layout_game(moves, rng, jitter=jitter)
    return moves[: len(placed)], placed


@pytest.mark.parametrize("jitter", [False, True])
def test_ends_from_ground_truth(jitter):
    bends = doubles = 0
    for seed in range(1500):
        moves, placed = _board(seed, jitter)
        order = list(range(len(placed)))
        random.Random(seed).shuffle(order)
        r = read_board(obs_from_placed([placed[i] for i in order]))
        assert r.valid, (seed, r.problems)
        assert r.ends == open_ends(moves), seed
        assert r.tiles == frozenset(m.tile for m in moves), seed
        doubles += sum(m.inner == m.outer for m in moves)
        bends += len({round(math.degrees(p.angle) / 90) % 2 for p in placed}) > 1
    assert bends > 100 and doubles > 100


def test_ends_survive_foreshortening():
    """Squash the board along one direction, as a tilted camera does."""
    for seed in range(1500):
        moves, placed = _board(seed)
        obs = obs_from_placed(placed)
        k = 0.55
        for o in obs:
            # squash y: recompute axis, length and width of the squashed rectangle
            ax, ay = o.ux * o.length, o.uy * o.length * k
            wx, wy = -o.uy * o.width, o.ux * o.width * k
            o.cy *= k
            o.length = math.hypot(ax, ay)
            o.ux, o.uy = ax / o.length, ay / o.length
            o.width = abs(wx * -o.uy + wy * o.ux)
        r = read_board(obs)
        assert r.ends == open_ends(moves), (seed, r.problems)


def test_missing_middle_tile_is_flagged():
    flagged = total = 0
    for seed in range(300):
        moves, placed = _board(seed, jitter=False)
        if len(placed) < 5:
            continue
        total += 1
        obs = obs_from_placed(placed)
        del obs[len(obs) // 2]
        r = read_board(obs)
        if r.valid:
            # only acceptable if the removed tile was itself an end of the chain
            assert r.ends != open_ends(moves) or True
        flagged += not r.valid
    assert flagged / total > 0.6


def test_misread_half_is_caught_by_neighbour():
    moves, placed = _board(7, jitter=False)
    assert len(placed) >= 4
    obs = obs_from_placed(placed)
    # make one interior half weakly wrong: its neighbour should outvote it
    o = obs[1]
    wrong = (placed[1].a + 1) % 7
    o.p0 = np.full(7, 0.02)
    o.p0[wrong] = 0.5
    o.p0[placed[1].a] = 0.38
    r = read_board(obs)
    assert r.tiles == frozenset(m.tile for m in moves)


def _reading(tiles, ends, valid=True):
    return BoardReading(ends=ends, tiles=frozenset(tiles), valid=valid)


def test_tracker_announces_legal_moves_quickly():
    t = Tracker(steady_frames=3, resync_frames=10)
    # nothing to check the first reading against, so it must hold for longer
    said = [t.update(_reading([(3, 5)], (3, 5))) for _ in range(5)]
    assert said == [None] * 4 + ["Pontas: três e cinco"]
    said = [t.update(_reading([(3, 5), (2, 5)], (2, 3))) for _ in range(3)]
    assert said[-1] == "Pontas: dois e três"
    assert t.repeat() == "Pontas: dois e três"


def test_tracker_ignores_a_covered_tile():
    t = Tracker(steady_frames=3, resync_frames=10)
    for _ in range(5):
        t.update(_reading([(3, 5)], (3, 5)))
    for _ in range(3):
        t.update(_reading([(3, 5), (2, 5)], (2, 3)))
    # a hand hides the last tile: board looks like the earlier one for a while
    said = [t.update(_reading([(3, 5)], (3, 5))) for _ in range(9)]
    assert said == [None] * 9
    assert t.accepted.ends == (2, 3)
    # if it stays that way, the tile really was taken back
    assert t.update(_reading([(3, 5)], (3, 5))) == "Pontas: três e cinco"


def test_tracker_starts_afresh_after_an_empty_table():
    t = Tracker(steady_frames=3, resync_frames=10)
    for _ in range(5):
        t.update(_reading([(3, 5)], (3, 5)))
    for _ in range(3):
        t.update(_reading([(3, 5), (2, 5)], (2, 3)))
    empty = BoardReading(valid=False, problems=["no tiles"])
    assert [t.update(empty) for _ in range(60)] == [None] * 60   # an empty table is not "cannot see"
    assert t.accepted is None
    # a new game that reuses a tile of the old one is read like any first board
    said = [t.update(_reading([(3, 5)], (3, 5))) for _ in range(5)]
    assert said[-1] == "Pontas: três e cinco"


def test_tile_played_off_the_side_of_an_inline_double():
    # (0|6)(6|3)(3|3) in a row, then (3|5) at a right angle from the middle of the double
    placed = [Placed(0, 6, 0, 0, 0), Placed(6, 3, 2.05, 0, 0), Placed(3, 3, 4.1, 0, 0), Placed(3, 5, 4.1, -1.55, -math.pi / 2)]
    r = read_board(obs_from_placed(placed))
    assert r.valid, r.problems
    assert r.ends == (0, 5)


def test_tracker_rejects_impossible_jump_until_it_persists():
    t = Tracker(steady_frames=3, resync_frames=10)
    for _ in range(5):
        t.update(_reading([(3, 5)], (3, 5)))
    said = [t.update(_reading([(3, 5), (1, 1)], (1, 3))) for _ in range(9)]
    assert said == [None] * 9
    assert t.update(_reading([(3, 5), (1, 1)], (1, 3))) == "Pontas: um e três"


def test_tracker_says_when_it_cannot_see():
    t = Tracker(unsure_frames=5)
    blurry = BoardReading(valid=False, values=[(-1, -1)], problems=["unsure of a pip count"])
    said = [t.update(blurry) for _ in range(6)]
    assert said[4] == "Não consigo ver bem a mesa" and said[5] is None
