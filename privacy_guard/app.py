"""Application loop: camera -> detect -> analyze -> blur controller -> overlay / preview."""
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

import cv2

from .analyzer import PersonAnalyzer, Verdict
from .config import Config
from .detector import PoseDetector
from .overlay_factory import create_overlay
from .person import Person
from .preview import Preview
from .recognition import FaceEmbedder, OwnerProfile
from .tracker import BlurController


@dataclass
class StepResult:
    people: List[Person]
    verdicts: List[Verdict]
    action: Optional[str]      # 'show', 'hide' or None


class PrivacyGuardApp:
    def __init__(self, cfg: Config, detector, analyzer: PersonAnalyzer, overlay,
                 preview: Optional[Preview] = None, capture=None):
        self.cfg = cfg
        self.detector = detector
        self.analyzer = analyzer
        self.overlay = overlay
        self.preview = preview
        self.capture = capture
        self.blur = BlurController(cfg)

    def step(self, frame, now: Optional[float] = None) -> StepResult:
        """Process one camera frame (no windows involved, so it is easy to test)."""
        now = time.time() if now is None else now
        people = self.detector.detect(frame)
        verdicts = self.analyzer.analyze_all(frame, people, now)
        action = self.blur.update(any(v.intruder for v in verdicts), now)
        if action == "show":
            self.overlay.show()
        elif action == "hide":
            self.overlay.hide()
        return StepResult(people, verdicts, action)

    def run(self) -> None:
        cap = self.capture or cv2.VideoCapture(self.cfg.camera_index)
        if not cap.isOpened():
            raise SystemExit("Could not open webcam.")
        mode = "enrolled" if self.cfg.use_enrollment else "direct"
        self.overlay.open()
        print("Privacy Guard running. Press 'q' in a window (or Ctrl+C here) to quit.")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = self.step(frame)
                if self.preview is not None:
                    self.preview.render(frame, result.people, result.verdicts, self.blur.blurred, mode)
                self.overlay.pump()
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            cap.release()
            self.overlay.close()
            cv2.destroyAllWindows()


def build_app(cfg: Config) -> PrivacyGuardApp:
    """Create the real app: YOLO detector, optional face recognition, overlay and preview."""
    embedder = owner = None
    if cfg.use_enrollment:
        owner = OwnerProfile.load()
        if owner is None:
            sys.exit("No owner enrolled yet. Run:  python enroll.py   (or start with:  python main.py --no-enroll)")
        embedder = FaceEmbedder()
    detector = PoseDetector(cfg)
    analyzer = PersonAnalyzer(cfg, embedder=embedder, owner=owner)
    return PrivacyGuardApp(cfg, detector, analyzer, create_overlay(cfg),
                           Preview() if cfg.show_preview else None)
