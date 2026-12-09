import math

from privacy_guard.config import Config
from privacy_guard.distance import estimate_distance_cm


def test_bigger_eye_gap_means_closer():
    cfg = Config()
    assert estimate_distance_cm(80, 640, cfg) < estimate_distance_cm(40, 640, cfg) < estimate_distance_cm(20, 640, cfg)


def test_known_value():
    cfg = Config()   # hfov 65 deg, eyes 6.3 cm, 640px wide -> focal ~502 px
    assert 60 < estimate_distance_cm(50, 640, cfg) < 66


def test_scales_with_resolution():
    cfg = Config()   # same person, twice the resolution -> twice the eye pixels -> same distance
    a = estimate_distance_cm(50, 640, cfg)
    b = estimate_distance_cm(100, 1280, cfg)
    assert abs(a - b) < 1e-6


def test_zero_eye_gap_is_infinite():
    assert math.isinf(estimate_distance_cm(0, 640, Config()))


def test_wider_fov_gives_smaller_distance():
    narrow, wide = Config(camera_hfov_deg=55), Config(camera_hfov_deg=80)
    assert estimate_distance_cm(50, 640, wide) < estimate_distance_cm(50, 640, narrow)
