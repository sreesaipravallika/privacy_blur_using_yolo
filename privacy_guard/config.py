"""All tunable settings in one place. Edit config.json (no code changes needed) to override any default."""
import json
from dataclasses import dataclass, fields, asdict
from pathlib import Path
from typing import Optional, Tuple

from .paths import CONFIG_PATH


@dataclass
class Config:
    # --- mode ---
    use_enrollment: bool = True        # True: match faces against the enrolled owner. False: biggest person = you.
    show_preview: bool = True          # show the debug webcam window with boxes and labels

    # --- camera / detector ---
    camera_index: int = 0
    model_path: str = "yolov8n-pose.pt"  # yolov8s-pose.pt = more accurate, slower
    img_size: int = 960                  # larger = sees small/far people better, slower
    person_conf: float = 0.5             # min person-detection confidence
    kp_conf: float = 0.6                 # min confidence of nose and eye keypoints
    shoulder_conf: float = 0.4           # both shoulders must be seen (rejects hands/objects)

    # --- "is this person looking at the screen?" ---
    min_eye_dist_px: float = 10.0
    yaw_range: Tuple[float, float] = (0.30, 0.70)   # nose position between the eyes; 0.5 = facing the camera

    # --- distance filter ---
    max_distance_cm: float = 150.0       # ignore anyone farther than this
    camera_hfov_deg: float = 65.0        # webcam horizontal field of view (calibrate)
    eye_spacing_cm: float = 6.3          # average human pupil distance

    # --- owner recognition ---
    owner_threshold: float = 0.35        # similarity >= this => owner. Lower = more forgiving of you
    min_eye_dist_id_px: float = 18.0     # smaller faces are too small to identify => ignored
    owner_sticky_sec: float = 3.0        # keep treating a box as the owner for this long after a match
    owner_sticky_iou: float = 0.4
    owner_sticky_min_score: float = 0.15

    # --- blur behaviour ---
    frames_to_blur: int = 8              # consecutive frames of an intruder looking before blurring
    seconds_to_unblur: float = 1.0       # nobody looking for this long => un-blur
    blur_downscale: float = 0.04         # snapshot blur only: lower = stronger blur

    # --- live blur overlay (Windows + PyQt6) ---
    overlay_mode: str = "live"           # "live" = real-time blur (falls back to snapshot); "snapshot" = blurred screenshot
    live_blur_style: str = "acrylic"     # "acrylic" (frosted glass) or "blur" (classic)
    live_tint_rgb: Tuple[int, int, int] = (15, 15, 25)   # colour laid over the blur
    live_tint_alpha: int = 160           # 1-255: higher = darker tint = text more hidden
    live_click_through: bool = True      # True: typing/clicking still reaches the app under the blur

    # --- enrollment ---
    enroll_samples: int = 20
    enroll_interval_sec: float = 0.35
    enroll_min_eye_px: float = 40.0
    enroll_kp_conf: float = 0.6
    enroll_img_size: int = 640
    enroll_min_samples: int = 8
    enroll_diversity: float = 0.985      # skip a sample nearly identical to the previous one

    @classmethod
    def load(cls, path: Optional[Path] = CONFIG_PATH) -> "Config":
        """Defaults, overridden by values found in config.json (keys starting with '_' are comments)."""
        cfg = cls()
        if path and Path(path).exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            known = {f.name for f in fields(cls)}
            for key, value in data.items():
                if key.startswith("_"):
                    continue
                if key not in known:
                    print(f"[config] unknown setting ignored: {key}")
                    continue
                setattr(cfg, key, tuple(value) if key in ("yaw_range", "live_tint_rgb") else value)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Fail early, with a clear message, on a bad setting."""
        if self.overlay_mode not in ("live", "snapshot"):
            raise ValueError(f'overlay_mode must be "live" or "snapshot", got {self.overlay_mode!r}')
        if self.live_blur_style not in ("acrylic", "blur"):
            raise ValueError(f'live_blur_style must be "acrylic" or "blur", got {self.live_blur_style!r}')
        if not (1 <= int(self.live_tint_alpha) <= 255):
            raise ValueError("live_tint_alpha must be between 1 and 255")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["yaw_range"] = list(self.yaw_range)
        d["live_tint_rgb"] = list(self.live_tint_rgb)
        return d
