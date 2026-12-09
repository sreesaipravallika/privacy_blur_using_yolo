import ctypes
import sys

import pytest

from privacy_guard import win_blur


def test_gradient_color_is_abgr():
    assert win_blur.gradient_color((0x11, 0x22, 0x33), 0x80) == 0x80332211


def test_gradient_alpha_is_clamped_to_at_least_1():
    assert win_blur.gradient_color((0, 0, 0), 0) >> 24 == 1
    assert win_blur.gradient_color((0, 0, 0), 999) >> 24 == 255


def test_accent_state_and_validation():
    assert win_blur.accent_state("acrylic") == 4
    assert win_blur.accent_state("blur") == 3
    with pytest.raises(ValueError):
        win_blur.accent_state("glitter")


def test_not_windows_returns_false(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert win_blur.enable_blur(1234) is False


def test_bad_style_is_rejected_even_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ValueError):
        win_blur.enable_blur(1234, style="nope")


def test_enable_blur_builds_the_right_windows_call(monkeypatch):
    """Fake the Windows API and check exactly what we would pass to SetWindowCompositionAttribute."""
    seen = {}

    def fake_set(hwnd, data_ref):
        data = data_ref._obj
        policy = ctypes.cast(data.Data, ctypes.POINTER(win_blur.AccentPolicy)).contents
        seen.update(hwnd=hwnd.value, attr=data.Attribute, size=data.SizeOfData,
                    state=policy.AccentState, color=policy.GradientColor)
        return 1

    class FakeUser32:
        SetWindowCompositionAttribute = staticmethod(fake_set)

    class FakeWinDLL:
        user32 = FakeUser32()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", FakeWinDLL(), raising=False)
    # plain functions accept argtypes/restype attributes only via a wrapper object, so give it one
    class Fn:
        def __init__(self, f): self.f = f
        def __call__(self, *a): return self.f(*a)
    FakeUser32.SetWindowCompositionAttribute = Fn(fake_set)

    assert win_blur.enable_blur(777, "acrylic", (1, 2, 3), 100) is True
    assert seen["hwnd"] == 777
    assert seen["attr"] == win_blur.WCA_ACCENT_POLICY
    assert seen["state"] == win_blur.ACCENT_ENABLE_ACRYLICBLURBEHIND
    assert seen["color"] == win_blur.gradient_color((1, 2, 3), 100)
    assert seen["size"] == ctypes.sizeof(win_blur.AccentPolicy)


def test_windows_refusing_returns_false(monkeypatch):
    class Fn:
        def __call__(self, *a): return 0

    class FakeUser32:
        SetWindowCompositionAttribute = Fn()

    class FakeWinDLL:
        user32 = FakeUser32()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", FakeWinDLL(), raising=False)
    assert win_blur.enable_blur(1) is False
