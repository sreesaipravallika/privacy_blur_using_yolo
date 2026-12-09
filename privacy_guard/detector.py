"""YOLOv8-pose wrapper: frame in, list of Person out."""
from typing import List, Optional

from .config import Config
from .paths import resolve_yolo_path
from .person import Person


class PoseDetector:
    def __init__(self, cfg: Config, conf: Optional[float] = None, imgsz: Optional[int] = None):
        from ultralytics import YOLO  # imported here so the rest of the package works without it (tests)
        self.model = YOLO(resolve_yolo_path(cfg.model_path))
        self.conf = cfg.person_conf if conf is None else conf
        self.imgsz = cfg.img_size if imgsz is None else imgsz

    def detect(self, frame) -> List[Person]:
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        kps = res.keypoints.xy.cpu().numpy()
        confs = res.keypoints.conf.cpu().numpy()
        return [Person(boxes[i], kps[i], confs[i]) for i in range(len(boxes))]
