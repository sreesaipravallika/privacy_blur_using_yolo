"""Central place for every file/folder location used by the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the project folder
MODELS_DIR = ROOT / "models"
EMBEDDING_MODEL_PATH = MODELS_DIR / "w600k_mbf.onnx"    # MobileFaceNet (ArcFace-style) face embedder
OWNER_PATH = ROOT / "owner.npy"                         # enrolled owner (numbers only, no photos)
CONFIG_PATH = ROOT / "config.json"

EMBEDDING_MODEL_ZIP_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
EMBEDDING_MODEL_ZIP_MEMBER = "w600k_mbf.onnx"


def resolve_yolo_path(name: str) -> str:
    """Use the YOLO weights file from the project folder if present; otherwise let Ultralytics download it."""
    candidate = Path(name)
    if not candidate.is_absolute():
        candidate = ROOT / name
    return str(candidate) if candidate.exists() else name
