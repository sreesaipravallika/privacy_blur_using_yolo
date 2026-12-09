"""Register the OWNER's face (run once, alone in front of the camera).

    python enroll.py

Look at the camera, then slowly turn your head a little left, right, up and down.
Saves owner.npy (numbers only, no photos). Delete that file to un-enroll. Press 'q' to cancel.
"""
from privacy_guard.config import Config
from privacy_guard.enrollment import run_enrollment


if __name__ == "__main__":
    run_enrollment(Config.load())
