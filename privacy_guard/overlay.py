"""The blur itself: a heavily blurred screenshot shown fullscreen, always on top."""
import cv2
import numpy as np

from .config import Config


class ScreenOverlay:
    WINDOW = "privacy-guard-overlay"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._sct = None
        self.visible = False

    def open(self) -> None:
        import mss  # imported here so the package can be tested without it
        self._sct = (getattr(mss, "MSS", None) or mss.mss)()

    def close(self) -> None:
        self.hide()
        if self._sct is not None:
            self._sct.close()
            self._sct = None

    def _blurred_screenshot(self) -> np.ndarray:
        monitor = self._sct.monitors[1]
        img = np.array(self._sct.grab(monitor))[:, :, :3]          # BGRA -> BGR
        h, w = img.shape[:2]
        f = self.cfg.blur_downscale
        small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (9, 9), 0)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    def show(self) -> None:
        img = self._blurred_screenshot()
        cv2.namedWindow(self.WINDOW, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(self.WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setWindowProperty(self.WINDOW, cv2.WND_PROP_TOPMOST, 1)
        cv2.imshow(self.WINDOW, img)
        self.visible = True

    def pump(self) -> None:
        """Nothing to do for the snapshot overlay (the main loop's waitKey refreshes its window)."""

    def hide(self) -> None:
        if self.visible:
            cv2.destroyWindow(self.WINDOW)
            self.visible = False
