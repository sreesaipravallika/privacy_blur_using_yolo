"""Estimate how far a person is from the webcam, from the pixel spacing of their eyes."""
import numpy as np

from .config import Config


def estimate_distance_cm(eye_px: float, frame_w: int, cfg: Config) -> float:
    """Pinhole camera model: distance = focal_px * real_eye_spacing / eye_spacing_in_pixels."""
    if eye_px < 1:
        return float("inf")
    focal_px = (frame_w / 2) / np.tan(np.radians(cfg.camera_hfov_deg / 2))
    return float(focal_px * cfg.eye_spacing_cm / eye_px)
