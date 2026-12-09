"""Window logic of the live overlay, run headless (Qt 'offscreen'). The Windows blur call itself is faked."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt  # noqa: E402

from privacy_guard import live_overlay  # noqa: E402
from privacy_guard.config import Config  # noqa: E402
from privacy_guard.live_overlay import LiveBlurOverlay, OverlayUnavailable  # noqa: E402


def test_available_is_false_off_windows():
    assert LiveBlurOverlay.available() is False


def test_one_window_per_screen_and_flags():
    o = LiveBlurOverlay(Config())
    o.open()
    try:
        assert len(o._windows) == len(o._app.screens()) >= 1
        flags = o._windows[0].windowFlags()
        assert flags & Qt.WindowType.FramelessWindowHint
        assert flags & Qt.WindowType.WindowStaysOnTopHint
        assert flags & Qt.WindowType.WindowTransparentForInput      # click-through by default
        assert o._windows[0].testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    finally:
        o.close()


def test_click_through_can_be_turned_off():
    o = LiveBlurOverlay(Config(live_click_through=False))
    o.open()
    try:
        assert not (o._windows[0].windowFlags() & Qt.WindowType.WindowTransparentForInput)
    finally:
        o.close()


def test_show_and_hide_when_windows_accepts(monkeypatch):
    calls = []
    monkeypatch.setattr(live_overlay, "enable_blur", lambda hwnd, style, rgb, alpha: calls.append((style, alpha)) or True)
    o = LiveBlurOverlay(Config(live_blur_style="blur", live_tint_alpha=200))
    o.open()
    try:
        o.show()
        assert o.visible and all(w.isVisible() for w in o._windows)
        assert calls and calls[0] == ("blur", 200)          # settings reach the blur call
        o.hide()
        assert not o.visible and not any(w.isVisible() for w in o._windows)
    finally:
        o.close()


def test_show_raises_and_hides_when_windows_refuses(monkeypatch):
    monkeypatch.setattr(live_overlay, "enable_blur", lambda *a, **k: False)
    o = LiveBlurOverlay(Config())
    o.open()
    try:
        with pytest.raises(OverlayUnavailable):
            o.show()
        assert not o.visible and not any(w.isVisible() for w in o._windows)   # never left half-shown
    finally:
        o.close()


def test_show_before_open_raises():
    with pytest.raises(OverlayUnavailable):
        LiveBlurOverlay(Config()).show()
