"""Small stateful helpers: owner tracking (so a hand over your face doesn't make you an intruder)
and the blur on/off state machine (so a quick glance doesn't make the screen flicker)."""
from typing import Optional

import numpy as np

from .config import Config
from .geometry import iou


class OwnerTracker:
    """Remembers the last box confirmed as the owner for a few seconds."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.box: Optional[np.ndarray] = None
        self.time = 0.0

    def confirm(self, box, now: float) -> None:
        self.box = np.array(box, dtype=float)
        self.time = now

    def is_sticky(self, box, score: float, now: float) -> bool:
        """True if this box overlaps the recently confirmed owner and its face score hasn't collapsed."""
        c = self.cfg
        return (self.box is not None
                and now - self.time <= c.owner_sticky_sec
                and iou(box, self.box) >= c.owner_sticky_iou
                and score >= c.owner_sticky_min_score)


class BlurController:
    """Turns per-frame 'an intruder is looking' flags into stable show/hide actions."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.blurred = False
        self.look_count = 0
        self.last_seen = 0.0

    def update(self, intruder_looking: bool, now: float) -> Optional[str]:
        """Returns 'show', 'hide' or None."""
        self.look_count = self.look_count + 1 if intruder_looking else 0
        if intruder_looking:
            self.last_seen = now
        if not self.blurred and self.look_count >= self.cfg.frames_to_blur:
            self.blurred = True
            return "show"
        if self.blurred and (now - self.last_seen) > self.cfg.seconds_to_unblur:
            self.blurred = False
            return "hide"
        return None
