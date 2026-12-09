"""Test helpers: build fake detections without needing YOLO or a camera."""
import numpy as np

from privacy_guard.person import Person


def make_person(cx=320, eye_px=50, cy=230, nose_dx=0.0, with_shoulders=True, conf=1.0) -> Person:
    """A frontal person. cx = horizontal centre, eye_px = pixel gap between the eyes."""
    k = np.zeros((17, 2), np.float32)
    c = np.full(17, conf, np.float32)
    h = eye_px / 2
    k[0] = [cx + nose_dx, cy + 30]            # nose
    k[1] = [cx + h, cy]                       # left eye (image right)
    k[2] = [cx - h, cy]                       # right eye (image left)
    k[3] = [cx + eye_px * 0.9, cy + 5]        # ears
    k[4] = [cx - eye_px * 0.9, cy + 5]
    k[5] = [cx + eye_px * 1.5, cy + 100]      # shoulders
    k[6] = [cx - eye_px * 1.5, cy + 100]
    if not with_shoulders:
        c[5] = c[6] = 0.05
    box = np.array([cx - eye_px * 2, cy - 80, cx + eye_px * 2, cy + 250], np.float32)
    return Person(box, k, c)


class FakeDetector:
    """Returns whatever people you put in .people."""
    def __init__(self, people=None):
        self.people = people or []

    def detect(self, frame):
        return self.people


class FakeEmbedder:
    """Returns a preset embedding (or one per call)."""
    def __init__(self, vec):
        self.vec = vec

    def embed(self, frame, kps):
        return self.vec


class FakeOverlay:
    def __init__(self):
        self.events = []

    def open(self): self.events.append("open")
    def close(self): self.events.append("close")
    def show(self): self.events.append("show")
    def hide(self): self.events.append("hide")
    def pump(self): pass


def unit(vec):
    v = np.asarray(vec, dtype=np.float32)
    return v / np.linalg.norm(v)
