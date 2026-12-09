"""Live (real-time) blur overlay.

One frameless, always-on-top, transparent PyQt6 window per monitor. Windows blurs whatever is behind each
window continuously (see win_blur.py), so you can keep working underneath and the blur always matches the screen.
By default the overlay is click-through, so typing and mouse input still reach the app below.

Same interface as ScreenOverlay: open() / show() / hide() / pump() / close() / visible.
"""
import importlib.util
import sys

from .config import Config
from .win_blur import enable_blur


class OverlayUnavailable(RuntimeError):
    """Raised when the live blur cannot be used on this machine (the caller falls back to the snapshot blur)."""


class LiveBlurOverlay:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._app = None
        self._windows = []
        self.visible = False

    @staticmethod
    def available() -> bool:
        """Live blur needs Windows and PyQt6."""
        return sys.platform == "win32" and importlib.util.find_spec("PyQt6") is not None

    # ---- lifecycle -------------------------------------------------------------------------------------------
    def open(self) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QWidget

        self._app = QApplication.instance() or QApplication([])
        flags = (Qt.WindowType.FramelessWindowHint
                 | Qt.WindowType.WindowStaysOnTopHint
                 | Qt.WindowType.Tool
                 | Qt.WindowType.WindowDoesNotAcceptFocus)
        if self.cfg.live_click_through:
            flags |= Qt.WindowType.WindowTransparentForInput

        self._windows = []
        for screen in self._app.screens():            # one window per monitor
            w = QWidget()
            w.setWindowFlags(flags)
            w.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            w.setGeometry(screen.geometry())
            w.winId()                                  # create the native window now
            self._windows.append(w)

    def show(self) -> None:
        if not self._windows:
            raise OverlayUnavailable("overlay not opened")
        for w in self._windows:
            w.show()
            w.raise_()
        self.pump()
        for w in self._windows:
            ok = enable_blur(int(w.winId()), self.cfg.live_blur_style,
                             tuple(self.cfg.live_tint_rgb), self.cfg.live_tint_alpha)
            if not ok:
                self.hide()
                raise OverlayUnavailable("Windows did not accept the live-blur request")
        self.visible = True

    def hide(self) -> None:
        for w in self._windows:
            w.hide()
        self.visible = False
        self.pump()

    def pump(self) -> None:
        """Let Qt process its events (call once per main-loop iteration)."""
        if self._app is not None:
            self._app.processEvents()

    def close(self) -> None:
        self.hide()
        for w in self._windows:
            w.close()
        self._windows = []
