"""Face recognition for owner matching.

Pipeline: YOLO keypoints (eyes + nose) -> 3-point alignment to a 112x112 crop
          -> MobileFaceNet (ArcFace-style) -> 512-d embedding -> cosine similarity to the owner.
Only embeddings (numbers) are stored - never photos.
"""
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .paths import (EMBEDDING_MODEL_PATH, EMBEDDING_MODEL_ZIP_MEMBER, EMBEDDING_MODEL_ZIP_URL,
                    MODELS_DIR, OWNER_PATH)
from .person import NOSE, L_EYE, R_EYE

# ArcFace reference positions (112x112) for: image-left eye, image-right eye, nose tip.
ARC_TEMPLATE = np.array(
    [[38.2946, 51.6963],
     [73.5318, 51.5014],
     [56.0252, 71.7366]],
    dtype=np.float32,
)


def ensure_model() -> None:
    """Download the embedding model once (127 MB zip) and keep only the 13 MB file we need."""
    if EMBEDDING_MODEL_PATH.exists():
        return
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = MODELS_DIR / "buffalo_s.zip"
    print("Downloading face-embedding model (one-time, ~127 MB)...")
    urllib.request.urlretrieve(EMBEDDING_MODEL_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        EMBEDDING_MODEL_PATH.write_bytes(z.read(EMBEDDING_MODEL_ZIP_MEMBER))
    zip_path.unlink()
    print("Model ready:", EMBEDDING_MODEL_PATH)


def align_face(frame_bgr, kps) -> Optional[np.ndarray]:
    """Warp the face to a 112x112 crop using eyes + nose (similarity transform)."""
    eyes = sorted([kps[L_EYE], kps[R_EYE]], key=lambda p: p[0])   # image-left first
    src = np.array([eyes[0], eyes[1], kps[NOSE]], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, ARC_TEMPLATE, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(frame_bgr, M, (112, 112), borderValue=0.0)


class FaceEmbedder:
    """Turns a face (found via YOLO keypoints) into a normalised 512-d vector."""

    def __init__(self):
        import onnxruntime as ort  # lazy: only needed when enrollment is used
        ensure_model()
        self.session = ort.InferenceSession(str(EMBEDDING_MODEL_PATH), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def embed_aligned(self, aligned_bgr) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None]
        out = self.session.run(None, {self.input_name: x})[0][0]
        return out / (np.linalg.norm(out) + 1e-9)

    def embed(self, frame_bgr, kps) -> Optional[np.ndarray]:
        aligned = align_face(frame_bgr, kps)
        return None if aligned is None else self.embed_aligned(aligned)


class OwnerProfile:
    """The enrolled owner: average embedding plus every enrolled sample."""

    def __init__(self, mean: np.ndarray, samples: np.ndarray):
        self.mean = mean
        self.samples = samples

    @classmethod
    def from_embeddings(cls, embeddings: List[np.ndarray]) -> "OwnerProfile":
        arr = np.stack(embeddings)
        mean = arr.mean(axis=0)
        mean = mean / (np.linalg.norm(mean) + 1e-9)
        return cls(mean, arr)

    def score(self, emb: np.ndarray) -> float:
        """Similarity to the owner (cosine). Best of: average embedding, closest enrolled sample."""
        return float(max(np.dot(self.mean, emb), np.max(self.samples @ emb)))

    def save(self, path: Path = OWNER_PATH) -> None:
        np.save(path, {"mean": self.mean, "samples": self.samples}, allow_pickle=True)

    @classmethod
    def load(cls, path: Path = OWNER_PATH) -> Optional["OwnerProfile"]:
        if not Path(path).exists():
            return None
        data = np.load(path, allow_pickle=True).item()
        return cls(data["mean"], data["samples"])


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))
