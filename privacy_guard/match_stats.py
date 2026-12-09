"""Statistics for tuning owner_threshold from real measurements (no camera or UI code here).

Idea: record face-similarity scores while YOU are in front of the camera, and again while a STRANGER is
(a friend, or a face photo on a phone). A good threshold sits between your lowest scores and the stranger's
highest scores.
"""
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

MIN_SAMPLES = 10          # samples needed per group before we trust the numbers
MAX_SAMPLES = 500         # keep memory bounded
GOOD_MARGIN = 0.15        # owner-low minus stranger-high at or above this = clearly separated


@dataclass
class Suggestion:
    threshold: Optional[float]     # None when there is not enough data
    verdict: str                   # need_data | provisional | good | narrow | overlap
    message: str
    owner_low: Optional[float] = None
    stranger_high: Optional[float] = None
    margin: Optional[float] = None

    @property
    def savable(self) -> bool:
        return self.verdict in ("provisional", "good", "narrow")


class ScoreCollector:
    """Holds the recorded scores for the two groups."""

    def __init__(self):
        self.owner = deque(maxlen=MAX_SAMPLES)
        self.stranger = deque(maxlen=MAX_SAMPLES)

    def add(self, kind: str, score: float) -> None:
        if kind not in ("owner", "stranger"):
            raise ValueError("kind must be 'owner' or 'stranger'")
        getattr(self, kind).append(float(score))

    def clear(self) -> None:
        self.owner.clear()
        self.stranger.clear()

    def stats(self, kind: str) -> dict:
        data = list(getattr(self, kind))
        if not data:
            return {"n": 0, "low": None, "avg": None, "high": None}
        return {"n": len(data), "low": min(data), "avg": float(np.mean(data)), "high": max(data)}


def suggest_threshold(owner_scores, stranger_scores) -> Suggestion:
    owner, stranger = list(owner_scores), list(stranger_scores)
    if len(owner) < MIN_SAMPLES:
        return Suggestion(None, "need_data",
                          f"Record yourself first: press 'o' and look at the camera ({len(owner)}/{MIN_SAMPLES} samples).")

    owner_low = float(np.percentile(owner, 5))          # ignores your rare worst frames

    if len(stranger) < MIN_SAMPLES:
        thr = round(min(0.9, max(0.20, owner_low - 0.10)), 2)
        return Suggestion(thr, "provisional",
                          f"Provisional {thr:.2f} (keeps you above it). Press 's' and record a stranger "
                          f"({len(stranger)}/{MIN_SAMPLES}) for a reliable value.",
                          owner_low=owner_low)

    stranger_high = float(np.percentile(stranger, 95))  # ignores the stranger's rare lucky frames
    margin = owner_low - stranger_high
    thr = round(min(0.9, max(0.05, (owner_low + stranger_high) / 2)), 2)

    if margin >= GOOD_MARGIN:
        verdict, msg = "good", f"Clear gap ({margin:.2f}). Use {thr:.2f}."
    elif margin > 0:
        verdict, msg = "narrow", (f"Gap is small ({margin:.2f}). {thr:.2f} works, but it is fragile: "
                                  f"re-enroll in better light for more margin.")
    else:
        verdict, msg = "overlap", (f"Your lowest scores ({owner_low:.2f}) overlap this stranger's highest "
                                   f"({stranger_high:.2f}). No threshold can separate you reliably: re-enroll "
                                   f"with better light and more head angles.")
    return Suggestion(thr, verdict, msg, owner_low, stranger_high, margin)


def save_threshold(path: Path, value: float) -> None:
    """Write owner_threshold into config.json, keeping every other setting in the file."""
    path = Path(path)
    data = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    data["owner_threshold"] = float(value)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
