"""Decides, for every detected person, what they are and whether they are an intruder looking at the screen.

Decision order for each person:
  1. not a real person (hand / arm / object)  -> ignored
  2. too far away to read the screen          -> ignored
  3. not facing the screen                    -> harmless
  4. facing the screen:
       enrolled mode -> compare face with the owner (owner / intruder)
       direct mode   -> everyone except the biggest person is an intruder
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import Config
from .distance import estimate_distance_cm
from .geometry import is_facing_screen, is_real_person
from .person import Person
from .recognition import FaceEmbedder, OwnerProfile
from .tracker import OwnerTracker

GREEN = (0, 255, 0)
RED = (0, 0, 255)
BLUE = (255, 200, 0)
GRAY = (140, 140, 140)
LIGHT_GRAY = (160, 160, 160)


@dataclass
class Verdict:
    label: str
    color: tuple
    intruder: bool = False
    distance_cm: Optional[float] = None


class PersonAnalyzer:
    def __init__(self, cfg: Config, embedder: Optional[FaceEmbedder] = None,
                 owner: Optional[OwnerProfile] = None, tracker: Optional[OwnerTracker] = None):
        if cfg.use_enrollment and (embedder is None or owner is None):
            raise ValueError("Enrollment mode needs an embedder and an enrolled owner.")
        self.cfg = cfg
        self.embedder = embedder
        self.owner = owner
        self.tracker = tracker or OwnerTracker(cfg)

    def analyze_all(self, frame, people: List[Person], now: float) -> List[Verdict]:
        owner_idx = None
        if not self.cfg.use_enrollment and people:
            owner_idx = int(np.argmax([p.area for p in people]))   # direct mode: biggest = you
        frame_w = frame.shape[1]
        return [self._analyze(frame, p, frame_w, i == owner_idx, now) for i, p in enumerate(people)]

    def _analyze(self, frame, p: Person, frame_w: int, is_biggest: bool, now: float) -> Verdict:
        cfg = self.cfg
        if not is_real_person(p, cfg):
            return Verdict("ignored", GRAY)

        dist = estimate_distance_cm(p.eye_distance, frame_w, cfg)
        too_far = dist > cfg.max_distance_cm

        if not cfg.use_enrollment:                                   # ---- direct mode
            if is_biggest:
                return Verdict("YOU", GREEN, False, dist)
            if too_far:
                return Verdict("far - ignored", GRAY, False, dist)
            if is_facing_screen(p, cfg):
                return Verdict("LOOKING", RED, True, dist)
            return Verdict("other", BLUE, False, dist)

        if too_far or p.eye_distance < cfg.min_eye_dist_id_px:       # ---- enrolled mode
            return Verdict("far - ignored", GRAY, False, dist)
        if not is_facing_screen(p, cfg):
            return Verdict("not looking", BLUE, False, dist)

        emb = self.embedder.embed(frame, p.kps)
        if emb is None:
            return Verdict("?", LIGHT_GRAY, False, dist)
        score = self.owner.score(emb)
        is_owner = score >= cfg.owner_threshold
        sticky = (not is_owner) and self.tracker.is_sticky(p.box, score, now)
        if is_owner:
            self.tracker.confirm(p.box, now)
        if is_owner or sticky:
            return Verdict(f"OWNER {score:.2f}" + ("~" if sticky else ""), GREEN, False, dist)
        return Verdict(f"INTRUDER {score:.2f}", RED, True, dist)
