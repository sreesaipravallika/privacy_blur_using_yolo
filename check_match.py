"""Check how well face matching separates YOU from other people, and set owner_threshold from real numbers.

    python check_match.py                 # live checker
    python check_match.py --re-enroll     # redo enrollment (use when lighting, glasses or hair changed a lot)

Keys in the window:
    o  start/stop recording YOUR scores        (only you in view)
    s  start/stop recording a STRANGER's scores (only the stranger in view: a friend, or a face photo on a phone)
    w  save the suggested owner_threshold into config.json
    c  clear recordings          q  quit

Tip: record about 10 seconds for each group, moving your head slightly. Use the lighting you normally work in.
"""
import argparse

import cv2

from privacy_guard.config import Config
from privacy_guard.detector import PoseDetector
from privacy_guard.enrollment import run_enrollment
from privacy_guard.match_check import MatchChecker
from privacy_guard.recognition import FaceEmbedder, OwnerProfile


def main():
    p = argparse.ArgumentParser(description="Live face-match score checker.")
    p.add_argument("--re-enroll", action="store_true", help="redo owner enrollment, then exit")
    args = p.parse_args()
    cfg = Config.load()

    if args.re_enroll:
        if run_enrollment(cfg):
            print("Done. Now run:  python check_match.py   to see your scores.")
        return

    owner = OwnerProfile.load()
    if owner is None:
        raise SystemExit("No owner enrolled yet. Run:  python enroll.py")

    checker = MatchChecker(cfg, PoseDetector(cfg), FaceEmbedder(), owner)
    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            faces = checker.scan(frame)
            checker.update(faces)
            checker.draw(frame, faces)
            cv2.imshow("Match checker", frame)
            if not checker.handle_key(cv2.waitKey(1)):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
