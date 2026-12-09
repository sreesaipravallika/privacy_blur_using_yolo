# Privacy Guard

Blurs your whole screen when **someone other than you** looks at your laptop.
Computer-vision project built with **YOLOv8-pose**, **face embeddings (ArcFace-style)** and **OpenCV**.
Everything runs locally on your machine. No video, photo or face data ever leaves your computer.

## Features

- **Detects every person** in the webcam view, including people in the background (YOLOv8-pose).
- **Owner enrollment**: register your face once; the app knows *who you are* instead of guessing "biggest person = you".
- **Match-score checker**: shows your face score next to a stranger's, suggests the best `owner_threshold` from real measurements, and saves it to `config.json`.
- **Looks-at-screen check** from head pose (nose, eyes, ears), so only people actually facing the screen count.
- **Distance filter**: ignores people farther than a limit you choose (default 150 cm), so corridor passers-by are ignored.
- **Fake-person rejection**: hands, arms and objects are filtered out by requiring both shoulders and sensible body geometry.
- **Owner tracking**: a hand over your chin won't turn you into an intruder.
- **Stable blur**: needs several frames in a row to blur and a short grace period to un-blur, so no flicker.
- **Live blur overlay** (Windows): Windows itself blurs whatever is behind a transparent, click-through window in real time, on every monitor. You can keep working underneath. Falls back to a blurred-screenshot overlay automatically if the live blur is unavailable.
- **Editable `config.json`**, command-line options, and a **test suite** (78 tests).

## How it works

```
webcam frame
   |
   v
YOLOv8-pose  ------------------>  people: box + 17 keypoints each
   |
   v  for every person
 [1] real person?     both shoulders + body geometry sensible   -- no  --> ignored (hand/object)
 [2] close enough?    distance from eye spacing  <= max_distance_cm   -- no  --> ignored (too far)
 [3] facing screen?   nose between eyes, not profile, not looking away   -- no  --> harmless
 [4] who is it?       align face -> MobileFaceNet embedding -> cosine similarity to owner
                         match   --> OWNER
                         no match --> INTRUDER
   |
   v
any INTRUDER for several frames in a row?  --> live blur overlay on every monitor
nobody looking for ~1 s?                   --> overlay removed
```

## Project structure

```
privacy_blur/
├── main.py                 run the app            (python main.py)
├── enroll.py               register your face     (python enroll.py)
├── check_match.py          live match-score checker, tunes owner_threshold (python check_match.py)
├── try_live_blur.py        test the live blur for a few seconds, no camera needed
├── config.json             all settings, editable without touching code
├── requirements.txt
├── privacy_guard/          the package
│   ├── app.py              main loop: camera -> detect -> analyze -> blur
│   ├── detector.py         YOLOv8-pose wrapper
│   ├── geometry.py         real-person and facing-screen rules (pure functions)
│   ├── distance.py         distance-in-cm estimate from eye spacing
│   ├── recognition.py      face alignment, embeddings, owner profile
│   ├── analyzer.py         per-person decision: ignored / owner / intruder
│   ├── tracker.py          owner tracking + blur on/off state machine
│   ├── overlay.py          snapshot blur (blurred screenshot) - the fallback
│   ├── live_overlay.py     live blur: transparent click-through PyQt6 window per monitor
│   ├── win_blur.py         Windows DWM call that turns a window into live acrylic/blur
│   ├── overlay_factory.py  picks live vs snapshot and falls back automatically
│   ├── preview.py          debug webcam window
│   ├── enrollment.py       enrollment procedure
│   ├── match_check.py      match-score checker: scan, record, draw, save
│   ├── match_stats.py      threshold suggestion maths (pure, no camera)
│   ├── config.py           settings dataclass + config.json loader
│   ├── paths.py            file locations
│   └── person.py           Person data type
└── tests/                  pytest suite (runs without a camera)
```

## Setup (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9 - 3.12 recommended.

## Usage

**1. Enroll yourself (once)**: sit alone in good light, then slowly turn your head a little left, right, up and down.

```
python enroll.py
```

**2. Run**

```
python main.py
```

Press `q` in the preview window to quit.

| Option | Meaning |
|---|---|
| `--no-enroll` | skip face recognition (biggest person = you) |
| `--no-preview` | hide the debug webcam window |
| `--overlay snapshot` | use the blurred-screenshot overlay instead of the live blur |
| `--camera 1` | use another camera |
| `--max-distance 100` | ignore people farther than 100 cm |
| `--config path.json` | use another settings file |

Preview colours: green = owner, red = intruder looking at the screen, blue = not looking, gray = ignored (far away or not a real person). Each box also shows its estimated distance in cm.

## Configuration

Edit `config.json` (delete a line to use the default). Most useful settings:

| Setting | Default | What it does |
|---|---|---|
| `owner_threshold` | 0.35 | Face-similarity needed to count as you. Lower if you blur yourself; higher for stricter matching |
| `max_distance_cm` | 150 | Ignore anyone farther than this |
| `camera_hfov_deg` | 65 | Webcam field of view. Calibrate so distances read right |
| `frames_to_blur` | 8 | Frames in a row an intruder must look before blurring |
| `seconds_to_unblur` | 1.0 | How long nobody must look before un-blurring |
| `yaw_range` | [0.30, 0.70] | How frontal a face must be to count as looking |
| `person_conf`, `kp_conf`, `shoulder_conf` | 0.5, 0.6, 0.4 | Detection strictness |
| `model_path` | yolov8n-pose.pt | Use `yolov8s-pose.pt` for better accuracy (slower) |
| `overlay_mode` | live | `live` = real-time blur (auto-falls back to snapshot), `snapshot` = blurred screenshot |
| `live_blur_style` | acrylic | `acrylic` (frosted glass) or `blur` (classic) |
| `live_tint_alpha` | 160 | 1-255. Darkness of the tint over the blur. **Raise it if you can still read text through the blur** |
| `live_click_through` | true | Typing and clicking still reach the app under the blur |

**Tuning face matching:** run `python check_match.py`, then press `o` and look at the camera for ~10 seconds (only you in view), press `o` again to stop. Press `s` and let a friend, or a face photo on a phone, face the camera for ~10 seconds (only them in view), press `s` to stop. The window suggests a threshold and tells you whether you and the stranger are clearly separated. Press `w` to save it to `config.json`. If the gap is small or overlapping, run `python check_match.py --re-enroll` in better light.

**Checking the live blur:** run `python try_live_blur.py` (add `--style blur` or `--alpha 220` to experiment). Text behind it must be unreadable; if it isn't, raise `live_tint_alpha`.

**Calibrating distance:** sit ~100 cm from the laptop and read the distance on your box. If it is too low, raise `camera_hfov_deg`; if too high, lower it.

## Tests

```
pip install pytest
pytest
```

The tests use fake detections, so they need no camera. Live-overlay window tests need PyQt6 and are skipped without it. They cover the geometry rules, distance estimate,
owner matching (including the "closer stranger" case and the owner-tracking case), blur timing, config loading,
and the full app loop.

## Privacy

- All processing is local; nothing is uploaded.
- Only face **embeddings** (numbers) are stored in `owner.npy`. No photos are saved.
- Delete `owner.npy` to remove your enrollment. It is listed in `.gitignore` so it is never committed by accident.

## Limitations

- "Looking at the screen" is estimated from head direction, not true eye gaze.
- Distance is an estimate from eye spacing (error roughly 10 - 20%).
- The live blur needs Windows 10 (1803+) or Windows 11 and PyQt6. Elsewhere the app uses the snapshot blur (a frozen screenshot taken when triggered).
- How strongly text is hidden by the live blur depends on your Windows version and settings; verify it with `try_live_blur.py`.
- Face matching depends on lighting; re-enroll if lighting changes a lot.
- Accuracy depends on the webcam and the room.

## Roadmap

- System tray icon and pause hotkey
- Start with Windows / run in the background
- Web app version for sharing and enrolling from a link
