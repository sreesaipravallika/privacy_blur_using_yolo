"""Owner enrollment: capture the owner's face once and save its embeddings to owner.npy."""
import time

import cv2
import numpy as np

from .config import Config
from .detector import PoseDetector
from .person import Person, NOSE, L_EYE, R_EYE
from .recognition import FaceEmbedder, OwnerProfile, similarity


def good_face(p: Person, cfg: Config) -> bool:
    """Is this face clear and frontal enough to be a useful enrollment sample?"""
    if min(p.confs[NOSE], p.confs[L_EYE], p.confs[R_EYE]) < cfg.enroll_kp_conf:
        return False
    xs = sorted([p.kps[L_EYE][0], p.kps[R_EYE][0]])
    eye_dist = xs[1] - xs[0]
    if eye_dist < cfg.enroll_min_eye_px:
        return False
    yaw = (p.kps[NOSE][0] - xs[0]) / eye_dist
    return 0.2 <= yaw <= 0.8     # a small head turn is fine - it adds useful variety


def run_enrollment(cfg: Config) -> bool:
    detector = PoseDetector(cfg, conf=0.4, imgsz=cfg.enroll_img_size)
    embedder = FaceEmbedder()
    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    samples, last_t, msg = [], 0.0, "Look at the camera"
    target = cfg.enroll_samples

    while len(samples) < target:
        ok, frame = cap.read()
        if not ok:
            break
        people = detector.detect(frame)
        color = (0, 165, 255)

        if not people:
            msg = "No person found - sit in front of the camera"
        elif len(people) > 1:
            msg, color = "Only ONE person must be in the frame", (0, 0, 255)
        elif not good_face(people[0], cfg):
            msg = "Face the camera, move a bit closer, improve light"
        else:
            msg, color = "Good - slowly turn your head a little", (0, 255, 0)
            now = time.time()
            if now - last_t >= cfg.enroll_interval_sec:
                emb = embedder.embed(frame, people[0].kps)
                if emb is not None and (not samples or similarity(samples[-1], emb) < cfg.enroll_diversity):
                    samples.append(emb)
                    last_t = now

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 40), (w, h), (30, 30, 30), -1)
        cv2.rectangle(frame, (0, h - 40), (int(w * len(samples) / target), h), (0, 200, 0), -1)
        cv2.putText(frame, f"{msg}   [{len(samples)}/{target}]", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("Enroll owner", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            print("Cancelled - nothing saved.")
            return False

    cap.release()
    cv2.destroyAllWindows()

    if len(samples) < cfg.enroll_min_samples:
        print("Not enough good samples collected. Try again with better light.")
        return False

    profile = OwnerProfile.from_embeddings(samples)
    sims = [float(np.dot(profile.mean, s)) for s in samples]
    print(f"Samples: {len(samples)}  |  consistency min/avg: {min(sims):.2f}/{np.mean(sims):.2f}")
    if min(sims) < 0.5:
        print("Warning: samples vary a lot (maybe two people or bad light). Consider re-enrolling.")
    profile.save()
    print("Owner enrolled and saved.")
    return True
