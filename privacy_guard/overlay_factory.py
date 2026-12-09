"""Chooses the blur overlay and makes sure there is ALWAYS a working fallback.

A privacy tool must never silently stop hiding the screen. If the live blur can't start or Windows refuses it,
we switch to the snapshot blur (a blurred screenshot) and say so.
"""
from .config import Config
from .live_overlay import LiveBlurOverlay
from .overlay import ScreenOverlay


class ResilientOverlay:
    """Wraps a primary overlay and a fallback overlay behind the same interface."""

    def __init__(self, primary, fallback):
        self.primary = primary
        self.fallback = fallback
        self._primary_ok = True
        self._fallback_open = False
        self._active = primary

    @property
    def visible(self) -> bool:
        return self._active.visible

    def open(self) -> None:
        try:
            self.primary.open()
        except Exception as e:                       # e.g. PyQt6 problem
            print(f"[overlay] live blur unavailable ({e}); using snapshot blur instead.")
            self._switch_to_fallback()

    def _switch_to_fallback(self) -> None:
        self._primary_ok = False
        if not self._fallback_open:
            self.fallback.open()
            self._fallback_open = True
        self._active = self.fallback

    def show(self) -> None:
        try:
            self._active.show()
        except Exception as e:
            if not self._primary_ok:
                raise
            print(f"[overlay] live blur failed ({e}); switching to snapshot blur.")
            self._switch_to_fallback()
            self._active.show()

    def hide(self) -> None:
        self._active.hide()

    def pump(self) -> None:
        self.primary.pump()
        if self._fallback_open:
            self.fallback.pump()

    def close(self) -> None:
        for o in (self.primary, self.fallback):
            try:
                o.close()
            except Exception:
                pass


def create_overlay(cfg: Config):
    """overlay_mode 'live' -> live blur with snapshot fallback; 'snapshot' -> snapshot blur only."""
    if cfg.overlay_mode == "live":
        if LiveBlurOverlay.available():
            return ResilientOverlay(LiveBlurOverlay(cfg), ScreenOverlay(cfg))
        print("[overlay] live blur needs Windows + PyQt6 (pip install PyQt6); using snapshot blur.")
    return ScreenOverlay(cfg)
