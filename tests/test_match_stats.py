import json

import pytest

from privacy_guard.match_stats import ScoreCollector, save_threshold, suggest_threshold

YOU = [0.70, 0.72, 0.68, 0.75, 0.71, 0.69, 0.73, 0.74, 0.70, 0.72, 0.71, 0.69]
STRANGER = [0.05, 0.10, 0.12, 0.08, 0.15, 0.09, 0.11, 0.07, 0.13, 0.10, 0.06, 0.12]


def test_need_data_when_too_few_owner_samples():
    s = suggest_threshold([0.7] * 3, [])
    assert s.verdict == "need_data" and s.threshold is None and not s.savable


def test_provisional_with_only_owner_samples():
    s = suggest_threshold(YOU, [])
    assert s.verdict == "provisional" and s.savable
    assert s.threshold < min(YOU)                       # keeps you above it


def test_good_separation_puts_threshold_between_groups():
    s = suggest_threshold(YOU, STRANGER)
    assert s.verdict == "good" and s.savable
    assert max(STRANGER) < s.threshold < min(YOU)
    assert s.margin > 0.15


def test_narrow_gap_is_flagged():
    stranger = [0.50, 0.52, 0.55, 0.51, 0.53, 0.54, 0.52, 0.50, 0.53, 0.51, 0.52, 0.54]
    s = suggest_threshold(YOU, stranger)
    assert s.verdict == "narrow" and s.savable


def test_overlap_is_not_savable_and_says_reenroll():
    lookalike = [0.66, 0.70, 0.72, 0.68, 0.71, 0.69, 0.73, 0.70, 0.67, 0.72, 0.71, 0.69]
    s = suggest_threshold(YOU, lookalike)
    assert s.verdict == "overlap" and not s.savable
    assert "re-enroll" in s.message


def test_one_bad_frame_does_not_ruin_the_suggestion():
    you_with_blip = YOU + [0.05]          # one terrible frame (blink, motion blur)
    assert suggest_threshold(you_with_blip, STRANGER).verdict == "good"


def test_collector_keeps_groups_separate_and_caps_size():
    c = ScoreCollector()
    c.add("owner", 0.7)
    c.add("stranger", 0.1)
    assert c.stats("owner")["n"] == 1 and c.stats("stranger")["n"] == 1
    for _ in range(700):
        c.add("owner", 0.5)
    assert c.stats("owner")["n"] == 500
    c.clear()
    assert c.stats("owner")["n"] == 0
    with pytest.raises(ValueError):
        c.add("friend", 0.3)


def test_save_threshold_keeps_other_settings(tmp_path):
    f = tmp_path / "config.json"
    f.write_text(json.dumps({"max_distance_cm": 90, "owner_threshold": 0.35}))
    save_threshold(f, 0.42)
    data = json.loads(f.read_text())
    assert data == {"max_distance_cm": 90, "owner_threshold": 0.42}


def test_save_threshold_creates_missing_file(tmp_path):
    f = tmp_path / "new.json"
    save_threshold(f, 0.5)
    assert json.loads(f.read_text()) == {"owner_threshold": 0.5}
