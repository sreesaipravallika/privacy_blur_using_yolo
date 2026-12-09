"""A full simulated checker session with a fake camera, detector and embedder (no hardware needed)."""
import json

import numpy as np

from privacy_guard.config import Config
from privacy_guard.match_check import MatchChecker
from privacy_guard.recognition import OwnerProfile
from tests.helpers import FakeDetector, make_person, unit

FRAME = np.zeros((480, 640, 3), np.uint8)
OWNER = unit(np.eye(512)[0])


class SwitchEmbedder:
    """Returns embeddings with a chosen similarity to the owner."""
    def __init__(self): self.sim = 0.7

    def embed(self, frame, kps):
        other = unit(np.eye(512)[1])
        return unit(OWNER * self.sim + other * np.sqrt(1 - self.sim ** 2))


def make_checker(tmp_path, people):
    cfg = Config(owner_threshold=0.35)
    owner = OwnerProfile.from_embeddings([OWNER, OWNER])
    emb = SwitchEmbedder()
    c = MatchChecker(cfg, FakeDetector(people), emb, owner, config_path=tmp_path / "config.json")
    return c, emb


def run_frames(c, n):
    last = []
    for _ in range(n):
        last = c.scan(FRAME)
        c.update(last)
    return last


def test_scan_reports_score_for_facing_person(tmp_path):
    c, emb = make_checker(tmp_path, [make_person()])
    emb.sim = 0.62
    faces = c.scan(FRAME)
    assert len(faces) == 1 and abs(faces[0].score - 0.62) < 0.01


def test_scan_skips_hands_far_people_and_looking_away(tmp_path):
    people = [make_person(with_shoulders=False), make_person(cx=500, eye_px=12), make_person(cx=100, nose_dx=28)]
    c, _ = make_checker(tmp_path, people)
    assert c.scan(FRAME) == []


def test_nothing_recorded_until_a_mode_is_chosen(tmp_path):
    c, _ = make_checker(tmp_path, [make_person()])
    run_frames(c, 5)
    assert c.collector.stats("owner")["n"] == 0


def test_full_session_records_both_groups_and_saves_threshold(tmp_path):
    c, emb = make_checker(tmp_path, [make_person()])

    c.handle_key(ord("o"))                      # record me
    emb.sim = 0.70
    run_frames(c, 15)
    c.handle_key(ord("o"))                      # stop

    c.handle_key(ord("s"))                      # record stranger
    emb.sim = 0.10
    run_frames(c, 15)
    c.handle_key(ord("s"))

    s = c.suggestion()
    assert s.verdict == "good" and 0.1 < s.threshold < 0.7

    c.handle_key(ord("w"))                      # save
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["owner_threshold"] == s.threshold
    assert "Saved" in c.message


def test_two_faces_in_view_are_not_recorded(tmp_path):
    """Mixing you and a stranger would corrupt both groups, so recording waits for exactly one face."""
    c, _ = make_checker(tmp_path, [make_person(cx=150), make_person(cx=480)])
    c.handle_key(ord("o"))
    run_frames(c, 10)
    assert c.collector.stats("owner")["n"] == 0 and c.waiting


def test_save_refused_without_enough_data(tmp_path):
    c, _ = make_checker(tmp_path, [make_person()])
    c.handle_key(ord("w"))
    assert not (tmp_path / "config.json").exists()
    assert "Nothing to save" in c.message


def test_clear_quit_and_unknown_keys(tmp_path):
    c, _ = make_checker(tmp_path, [make_person()])
    c.handle_key(ord("o")); run_frames(c, 3)
    assert c.handle_key(ord("c")) is True and c.collector.stats("owner")["n"] == 0 and c.mode is None
    assert c.handle_key(-1) is True and c.handle_key(ord("x")) is True
    assert c.handle_key(ord("q")) is False


def test_draw_and_panel_render_without_errors(tmp_path):
    c, _ = make_checker(tmp_path, [make_person()])
    c.handle_key(ord("o"))
    faces = run_frames(c, 3)
    frame = FRAME.copy()
    c.draw(frame, faces)
    assert frame.any()                          # something was drawn
    assert any("YOU:" in line for line in c.panel_lines())
