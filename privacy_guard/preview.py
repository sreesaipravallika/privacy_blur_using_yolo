"""Debug preview window: webcam feed with a box and label around every detected person."""
from typing import List

import cv2
import numpy as np

from .analyzer import Verdict
from .person import Person


class Preview:
    WINDOW = "preview"

    def render(self, frame, people: List[Person], verdicts: List[Verdict], blurred: bool, mode: str) -> None:
        for person, v in zip(people, verdicts):
            x1, y1, x2, y2 = person.box.astype(int)
            label = v.label
            if v.distance_cm is not None and np.isfinite(v.distance_cm):
                label = f"{label} {v.distance_cm:.0f}cm"
            cv2.rectangle(frame, (x1, y1), (x2, y2), v.color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, v.color, 2)
        status = f"people: {len(people)}  blurred: {blurred}  mode: {mode}"
        cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(self.WINDOW, frame)
