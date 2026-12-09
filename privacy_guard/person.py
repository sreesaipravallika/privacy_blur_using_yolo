"""Data type for one detected person (YOLOv8-pose output) and keypoint indices."""
from dataclasses import dataclass

import numpy as np

# COCO keypoint indices used by YOLOv8-pose
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = 0, 1, 2, 3, 4, 5, 6


@dataclass
class Person:
    box: np.ndarray     # [x1, y1, x2, y2] in pixels
    kps: np.ndarray     # (17, 2) keypoint xy in pixels
    confs: np.ndarray   # (17,) keypoint confidences

    @property
    def eye_distance(self) -> float:
        """Horizontal pixel distance between the two eyes."""
        return float(abs(self.kps[L_EYE][0] - self.kps[R_EYE][0]))

    @property
    def area(self) -> float:
        return float((self.box[2] - self.box[0]) * (self.box[3] - self.box[1]))
