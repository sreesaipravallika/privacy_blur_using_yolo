"""Live match-score checker: shows your face score vs a stranger's and suggests owner_threshold.

How it works: the same detection and recognition the app uses, but it displays every face's score instead
of blurring anything. Record scores for you ('o') and for a stranger ('s'), then save the suggestion ('w').
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2

from .analyzer import GREEN, RED
from .config import Config
from .geometry import is_facing_screen, is_real_person
from .match_stats import MIN_SAMPLES, ScoreCollector, save_threshold, suggest_threshold
from .paths import CONFIG_PATH
from .person import Person


@dataclass
class FaceScore:
    person: Person
    score: float


class MatchChecker:
    def __init__(self, cfg: Config, detector, embedder, owner, config_path: Path = CONFIG_PATH):
        self.cfg = cfg
        self.detector = detector
        self.embedder = embedder
        self.owner = owner
        self.config_path = config_path
        self.collector = ScoreCollector()
        self.mode = None            # None | "owner" | "stranger"
        self.waiting = False        # recording, but not exactly one face in view
        self.message = ""

    # ---- per frame -------------------------------------------------------------------------------------------
    def scan(self, frame) -> List[FaceScore]:
        """Score every face the real app would examine (real person, big enough, facing the screen)."""
        faces = []
        for p in self.detector.detect(frame):
            if not (is_real_person(p, self.cfg) and p.eye_distance >= self.cfg.min_eye_dist_id_px
                    and is_facing_screen(p, self.cfg)):
                continue
            emb = self.embedder.embed(frame, p.kps)
            if emb is not None:
                faces.append(FaceScore(p, self.owner.score(emb)))
        return faces

    def update(self, faces: List[FaceScore]) -> None:
        """Record a score only when exactly one face is in view, so the two groups never get mixed."""
        self.waiting = self.mode is not None and len(faces) != 1
        if self.mode is not None and len(faces) == 1:
            self.collector.add(self.mode, faces[0].score)

    # ---- keys ------------------------------------------------------------------------------------------------
    def toggle(self, mode: str) -> None:
        self.mode = None if self.mode == mode else mode
        self.message = ""

    def clear(self) -> None:
        self.collector.clear()
        self.mode, self.message = None, "Cleared."

    def suggestion(self):
        return suggest_threshold(self.collector.owner, self.collector.stranger)

    def save(self) -> str:
        s = self.suggestion()
        if not s.savable:
            self.message = "Nothing to save yet: " + s.message
        else:
            save_threshold(self.config_path, s.threshold)
            self.message = f"Saved owner_threshold = {s.threshold:.2f} to config.json. Restart main.py to use it."
        return self.message

    def handle_key(self, key: int) -> bool:
        """Returns False when the user asked to quit."""
        k = chr(key & 0xFF).lower() if key != -1 else ""
        if k == "q":
            return False
        if k == "o":
            self.toggle("owner")
        elif k == "s":
            self.toggle("stranger")
        elif k == "c":
            self.clear()
        elif k == "w":
            self.save()
        return True

    # ---- display ---------------------------------------------------------------------------------------------
    def panel_lines(self) -> List[str]:
        o, s = self.collector.stats("owner"), self.collector.stats("stranger")

        def fmt(st):
            if st["n"] == 0:
                return "n=0"
            return f"n={st['n']}  low={st['low']:.2f}  avg={st['avg']:.2f}  high={st['high']:.2f}"

        rec = {"owner": "RECORDING YOU", "stranger": "RECORDING STRANGER", None: "not recording"}[self.mode]
        if self.waiting:
            rec += "  (waiting: exactly ONE face must be in view)"
        lines = [f"threshold now: {self.cfg.owner_threshold:.2f}    {rec}",
                 f"YOU:      {fmt(o)}",
                 f"STRANGER: {fmt(s)}",
                 "-> " + self.suggestion().message]
        if self.message:
            lines.append(self.message)
        lines.append("o = record me   s = record stranger   c = clear   w = save suggestion   q = quit")
        return lines

    def draw(self, frame, faces: List[FaceScore]) -> None:
        for f in faces:
            x1, y1, x2, y2 = f.person.box.astype(int)
            match = f.score >= self.cfg.owner_threshold
            color = GREEN if match else RED
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{f.score:.2f} {'MATCH' if match else 'NO MATCH'}", (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        lines = self.panel_lines()
        h = 22 * len(lines) + 10
        cv2.rectangle(frame, (0, 0), (frame.shape[1], h), (30, 30, 30), -1)
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
