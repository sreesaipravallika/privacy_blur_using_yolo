"""Run Privacy Guard.

    python main.py                 # normal: recognise the enrolled owner (run enroll.py first)
    python main.py --no-enroll     # no enrollment: the biggest person in frame is treated as you
    python main.py --no-preview    # hide the debug webcam window
    python main.py --overlay snapshot   # use the blurred-screenshot overlay instead of the live blur
    python main.py --max-distance 100 --camera 1
"""
import argparse
from pathlib import Path

from privacy_guard.app import build_app
from privacy_guard.config import Config
from privacy_guard.paths import CONFIG_PATH


def parse_args():
    p = argparse.ArgumentParser(description="Blur the screen when someone other than the owner looks at it.")
    p.add_argument("--no-enroll", action="store_true", help="skip owner recognition (biggest person = you)")
    p.add_argument("--no-preview", action="store_true", help="do not show the debug webcam window")
    p.add_argument("--overlay", choices=["live", "snapshot"], help="blur type (default from config)")
    p.add_argument("--camera", type=int, help="camera index (default from config)")
    p.add_argument("--max-distance", type=float, help="ignore people farther than this many cm")
    p.add_argument("--config", type=Path, default=CONFIG_PATH, help="path to a config.json")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.load(args.config)
    if args.no_enroll:
        cfg.use_enrollment = False
    if args.no_preview:
        cfg.show_preview = False
    if args.overlay:
        cfg.overlay_mode = args.overlay
    if args.camera is not None:
        cfg.camera_index = args.camera
    if args.max_distance is not None:
        cfg.max_distance_cm = args.max_distance
    cfg.validate()
    build_app(cfg).run()


if __name__ == "__main__":
    main()
