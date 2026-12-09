"""End-to-end smoke tests of the main loop with a fake camera, fake detector and fake overlay."""
import cv2
import numpy as np

from privacy_guard.analyzer import PersonAnalyzer
from privacy_guard.app import PrivacyGuardApp
from privacy_guard.config import Config
from tests.helpers import FakeDetector, FakeOverlay, make_person

FRAME = np.zeros((480, 640, 3), np.uint8)


def direct_app(people, **cfg_kwargs):
    cfg = Config(use_enrollment=False, show_preview=False, frames_to_blur=3, seconds_to_unblur=1.0, **cfg_kwargs)
    overlay = FakeOverlay()
    return PrivacyGuardApp(cfg, FakeDetector(people), PersonAnalyzer(cfg), overlay), overlay


def test_blur_shows_after_streak_and_hides_after_delay():
    me, intruder = make_person(cx=200, eye_px=60), make_person(cx=480, eye_px=45)
    app, overlay = direct_app([me, intruder])
    actions = [app.step(FRAME, now=i * 0.1).action for i in range(4)]
    assert actions == [None, None, "show", None]
    app.detector.people = [me]                          # the intruder leaves
    assert app.step(FRAME, now=0.5).action is None      # grace period
    assert app.step(FRAME, now=2.0).action == "hide"
    assert overlay.events == ["show", "hide"]


def test_alone_never_blurs():
    app, overlay = direct_app([make_person()])
    for i in range(20):
        app.step(FRAME, now=i * 0.1)
    assert overlay.events == []


def test_far_passerby_never_blurs():
    app, overlay = direct_app([make_person(cx=200, eye_px=60), make_person(cx=480, eye_px=14)])
    for i in range(20):
        app.step(FRAME, now=i * 0.1)
    assert overlay.events == []


def test_run_loop_quits_on_q_and_cleans_up(monkeypatch):
    class Cap:
        def __init__(self): self.reads = 0; self.released = False
        def isOpened(self): return True
        def read(self): self.reads += 1; return True, FRAME.copy()
        def release(self): self.released = True

    cap = Cap()
    app, overlay = direct_app([make_person()])
    app.capture = cap
    monkeypatch.setattr(cv2, "waitKey", lambda d: ord("q") if cap.reads >= 3 else 0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    app.run()
    assert cap.reads == 3 and cap.released
    assert overlay.events == ["open", "close"]
