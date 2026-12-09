"""Pure geometry rules on keypoints: is it a real person, and are they facing the screen?"""
import numpy as np

from .config import Config
from .person import Person, NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER


def is_real_person(p: Person, cfg: Config) -> bool:
    """A real person shows clear face keypoints AND both shoulders, with sensible geometry.
    This rejects hands, arms and objects that YOLO sometimes mistakes for a person."""
    k, c = p.kps, p.confs
    if min(c[NOSE], c[L_EYE], c[R_EYE]) < cfg.kp_conf:
        return False
    if min(c[L_SHOULDER], c[R_SHOULDER]) < cfg.shoulder_conf:
        return False
    eye_dist = p.eye_distance
    if eye_dist < 1:
        return False
    shoulder_w = abs(k[L_SHOULDER][0] - k[R_SHOULDER][0])
    if not (1.2 <= shoulder_w / eye_dist <= 7.0):            # shoulders are ~3x the eye distance
        return False
    eye_mid_y = (k[L_EYE][1] + k[R_EYE][1]) / 2
    shoulder_mid_y = (k[L_SHOULDER][1] + k[R_SHOULDER][1]) / 2
    if eye_mid_y >= shoulder_mid_y:                          # eyes must be above the shoulders
        return False
    if abs(k[L_EYE][1] - k[R_EYE][1]) > 0.6 * eye_dist:      # eyes roughly level
        return False
    return True


def is_facing_screen(p: Person, cfg: Config) -> bool:
    """Head roughly pointed at the camera (a laptop webcam sits just above the screen)."""
    if not is_real_person(p, cfg):
        return False
    k, c = p.kps, p.confs
    xs = sorted([k[L_EYE][0], k[R_EYE][0]])
    eye_dist = xs[1] - xs[0]
    if eye_dist < cfg.min_eye_dist_px:
        return False

    # Yaw: the nose sits midway between the eyes when facing the camera.
    yaw_ratio = (k[NOSE][0] - xs[0]) / eye_dist
    if not (cfg.yaw_range[0] <= yaw_ratio <= cfg.yaw_range[1]):
        return False

    # Profile check: only one ear clearly visible => head turned sideways.
    l_ear, r_ear = c[L_EAR], c[R_EAR]
    if (l_ear > 0.7) != (r_ear > 0.7) and max(l_ear, r_ear) > 0.7 and min(l_ear, r_ear) < 0.3:
        return False

    # Pitch: nose must be below the eye line (not looking sharply up/away).
    eye_mid_y = (k[L_EYE][1] + k[R_EYE][1]) / 2
    if not (0.05 * eye_dist <= k[NOSE][1] - eye_mid_y <= 1.2 * eye_dist):
        return False
    return True


def iou(a, b) -> float:
    """Intersection-over-union of two [x1, y1, x2, y2] boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0
