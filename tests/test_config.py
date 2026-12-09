import json

from privacy_guard.config import Config


def test_defaults_when_no_file(tmp_path):
    assert Config.load(tmp_path / "missing.json") == Config()


def test_overrides_and_comments(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"_note": "ignored", "max_distance_cm": 90, "yaw_range": [0.4, 0.6]}))
    cfg = Config.load(f)
    assert cfg.max_distance_cm == 90
    assert cfg.yaw_range == (0.4, 0.6)
    assert cfg.frames_to_blur == Config().frames_to_blur      # untouched keys keep defaults


def test_unknown_key_is_ignored(tmp_path, capsys):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"not_a_setting": 1}))
    Config.load(f)
    assert "unknown setting" in capsys.readouterr().out


def test_roundtrip_to_dict():
    d = Config().to_dict()
    assert d["use_enrollment"] is True and d["yaw_range"] == [0.3, 0.7]


def test_live_overlay_defaults_and_roundtrip(tmp_path):
    cfg = Config()
    assert cfg.overlay_mode == "live" and cfg.live_blur_style == "acrylic" and cfg.live_click_through
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"live_tint_rgb": [1, 2, 3], "overlay_mode": "snapshot"}))
    loaded = Config.load(f)
    assert loaded.live_tint_rgb == (1, 2, 3) and loaded.overlay_mode == "snapshot"


def test_invalid_overlay_settings_fail_early(tmp_path):
    import pytest
    for bad in ({"overlay_mode": "disco"}, {"live_blur_style": "mud"}, {"live_tint_alpha": 0}, {"live_tint_alpha": 300}):
        f = tmp_path / "bad.json"
        f.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            Config.load(f)
