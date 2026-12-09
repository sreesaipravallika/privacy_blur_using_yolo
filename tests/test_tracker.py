from privacy_guard.config import Config
from privacy_guard.tracker import BlurController, OwnerTracker


def test_blur_needs_consecutive_frames():
    ctl = BlurController(Config(frames_to_blur=3))
    assert ctl.update(True, 0.0) is None
    assert ctl.update(True, 0.1) is None
    assert ctl.update(True, 0.2) == "show"
    assert ctl.blurred


def test_single_glance_does_not_blur():
    ctl = BlurController(Config(frames_to_blur=3))
    ctl.update(True, 0.0)
    ctl.update(False, 0.1)          # breaks the streak
    ctl.update(True, 0.2)
    assert ctl.update(True, 0.3) is None


def test_unblur_after_delay():
    ctl = BlurController(Config(frames_to_blur=1, seconds_to_unblur=1.0))
    assert ctl.update(True, 0.0) == "show"
    assert ctl.update(False, 0.5) is None       # still within the grace period
    assert ctl.update(False, 1.2) == "hide"
    assert not ctl.blurred


def test_owner_sticky_window():
    cfg = Config(owner_sticky_sec=3.0, owner_sticky_iou=0.4, owner_sticky_min_score=0.15)
    t = OwnerTracker(cfg)
    box = [100, 100, 300, 400]
    assert not t.is_sticky(box, 0.2, 0.0)       # nothing confirmed yet
    t.confirm(box, 0.0)
    assert t.is_sticky(box, 0.2, 1.0)           # same box, recent, score not collapsed
    assert not t.is_sticky(box, 0.05, 1.0)      # score collapsed
    assert not t.is_sticky(box, 0.2, 5.0)       # too old
    assert not t.is_sticky([500, 100, 700, 400], 0.2, 1.0)   # a different person elsewhere
