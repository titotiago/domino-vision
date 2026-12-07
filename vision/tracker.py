"""Turns a stream of per-frame board readings into spoken announcements.

A reading is accepted only when it is internally valid and has been seen
unchanged for several frames. A board that simply adds one legal tile to the
accepted one needs fewer frames than one that contradicts it.
"""
from __future__ import annotations

from dataclasses import dataclass

from .chain import BoardReading

NAMES = {
    "pt": ["branco", "um", "dois", "três", "quatro", "cinco", "seis"],
    "en": ["blank", "one", "two", "three", "four", "five", "six"],
}


def phrase(ends: tuple[int, int], lang: str = "pt") -> str:
    n = NAMES[lang]
    if lang == "pt":
        return f"Pontas: {n[ends[0]]} e {n[ends[1]]}"
    return f"Ends: {n[ends[0]]} and {n[ends[1]]}"


@dataclass
class Accepted:
    tiles: frozenset
    ends: tuple[int, int]


class Tracker:
    def __init__(self, steady_frames: int = 4, resync_frames: int = 20, unsure_frames: int = 40, lang: str = "pt",
                 first_frames: int | None = None, shrink_frames: int | None = None):
        self.set_rates(steady_frames, resync_frames, unsure_frames, first_frames, shrink_frames)
        self._empty = 0
        self.lang = lang
        self.accepted: Accepted | None = None
        self._candidate: Accepted | None = None
        self._count = 0
        self._bad = 0
        self._warned = False

    def set_rates(self, steady_frames: int, resync_frames: int, unsure_frames: int,
                  first_frames: int | None = None, shrink_frames: int | None = None) -> None:
        """Frame counts for each wait. They depend on how many frames per second
        are really processed, so a live caller may update them as it measures that."""
        self.steady_frames = steady_frames
        self.resync_frames = resync_frames
        self.unsure_frames = unsure_frames
        # the first reading has nothing to be checked against, so it must hold longer
        self.first_frames = first_frames if first_frames is not None else max(steady_frames, resync_frames // 2)
        # tiles rarely leave the table during a game: a smaller board is usually
        # a hand or an arm in the way, so it must hold longer
        self.shrink_frames = shrink_frames if shrink_frames is not None else resync_frames * 2
        # an empty table for this long means the game was cleared: start afresh
        self.empty_frames = max(steady_frames, resync_frames // 2)

    @staticmethod
    def rates_for(fps: float) -> tuple[int, int, int]:
        """(steady, resync, unsure) frame counts for 0.4 s, 2.5 s and 5 s at this speed."""
        return max(2, round(fps * 0.4)), max(4, round(fps * 2.5)), max(8, round(fps * 5))

    def legal_step(self, new: Accepted) -> bool:
        """True if `new` is the accepted board plus exactly one legally played tile."""
        old = self.accepted
        if old is None:
            return False
        added = new.tiles - old.tiles
        if len(added) != 1 or not old.tiles <= new.tiles:
            return False
        a, b = next(iter(added))
        for inner, outer in ((a, b), (b, a)):
            for k in (0, 1):
                if old.ends[k] == inner and tuple(sorted((outer, old.ends[1 - k]))) == new.ends:
                    return True
        return False

    def _frames_needed(self, new: Accepted) -> int:
        old = self.accepted
        if old is None:
            return self.first_frames
        if self.legal_step(new):
            return self.steady_frames
        if new.tiles < old.tiles:
            # the last tile taken back looks the same as a hand resting on it
            took_back = Tracker(lang=self.lang)
            took_back.accepted = new
            return self.resync_frames if took_back.legal_step(old) else self.shrink_frames
        return self.resync_frames

    def update(self, reading: BoardReading) -> str | None:
        """Feed one frame. Returns text to speak, or None."""
        if not reading.valid and not reading.values:   # nothing on the table at all
            self._candidate, self._count = None, 0
            self._empty += 1
            if self._empty >= self.empty_frames:
                self.accepted, self._bad, self._warned = None, 0, False
            return None
        self._empty = 0
        if not reading.valid:
            self._candidate, self._count = None, 0
            self._bad += 1
            if self._bad >= self.unsure_frames and not self._warned:
                self._warned = True
                return "Não consigo ver bem a mesa" if self.lang == "pt" else "I can't see the board clearly"
            return None
        cur = Accepted(reading.tiles, reading.ends)
        if self.accepted is not None and cur == self.accepted:
            self._candidate, self._count, self._bad, self._warned = None, 0, 0, False
            return None
        if cur == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = cur, 1
        need = self._frames_needed(cur)
        if self._count >= need:
            self.accepted = cur
            self._candidate, self._count, self._bad, self._warned = None, 0, 0, False
            return phrase(cur.ends, self.lang)
        return None

    def repeat(self) -> str:
        if self.accepted is None:
            return "Ainda não vi o jogo" if self.lang == "pt" else "I have not seen the board yet"
        return phrase(self.accepted.ends, self.lang)
