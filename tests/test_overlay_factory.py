from privacy_guard import overlay_factory
from privacy_guard.config import Config
from privacy_guard.overlay import ScreenOverlay
from privacy_guard.overlay_factory import ResilientOverlay, create_overlay


class Rec:
    """Records calls; can be told to fail."""
    def __init__(self, fail_open=False, fail_show=False):
        self.events, self.visible = [], False
        self.fail_open, self.fail_show = fail_open, fail_show

    def open(self):
        if self.fail_open: raise RuntimeError("no PyQt")
        self.events.append("open")

    def show(self):
        if self.fail_show: raise RuntimeError("refused")
        self.events.append("show"); self.visible = True

    def hide(self): self.events.append("hide"); self.visible = False
    def pump(self): self.events.append("pump")
    def close(self): self.events.append("close")


def test_uses_primary_when_it_works():
    p, f = Rec(), Rec()
    o = ResilientOverlay(p, f)
    o.open(); o.show()
    assert "show" in p.events and f.events == []
    assert o.visible


def test_falls_back_when_primary_show_fails():
    p, f = Rec(fail_show=True), Rec()
    o = ResilientOverlay(p, f)
    o.open(); o.show()
    assert f.events[:2] == ["open", "show"]       # fallback opened lazily, then shown
    assert o.visible
    o.hide()
    assert "hide" in f.events                      # later calls go to the fallback


def test_falls_back_when_primary_cannot_open():
    p, f = Rec(fail_open=True), Rec()
    o = ResilientOverlay(p, f)
    o.open(); o.show()
    assert f.events[:2] == ["open", "show"]


def test_close_closes_both_even_if_one_raises():
    class Boom(Rec):
        def close(self): raise RuntimeError("x")
    p, f = Boom(), Rec()
    o = ResilientOverlay(p, f)
    o.open(); o._switch_to_fallback()
    o.close()
    assert "close" in f.events


def test_snapshot_mode_gives_plain_snapshot_overlay():
    assert isinstance(create_overlay(Config(overlay_mode="snapshot")), ScreenOverlay)


def test_live_unavailable_falls_back_to_snapshot(monkeypatch, capsys):
    monkeypatch.setattr(overlay_factory.LiveBlurOverlay, "available", staticmethod(lambda: False))
    assert isinstance(create_overlay(Config(overlay_mode="live")), ScreenOverlay)
    assert "snapshot" in capsys.readouterr().out


def test_live_available_gives_resilient_overlay(monkeypatch):
    monkeypatch.setattr(overlay_factory.LiveBlurOverlay, "available", staticmethod(lambda: True))
    assert isinstance(create_overlay(Config(overlay_mode="live")), ResilientOverlay)
