from privacy_guard.config import Config
from privacy_guard.geometry import is_facing_screen, is_real_person, iou
from tests.helpers import make_person

cfg = Config()


def test_real_person_facing_camera():
    p = make_person()
    assert is_real_person(p, cfg)
    assert is_facing_screen(p, cfg)


def test_hand_or_object_without_shoulders_is_rejected():
    assert not is_real_person(make_person(with_shoulders=False), cfg)


def test_garbage_geometry_is_rejected():
    p = make_person()
    p.kps[5] = [p.kps[0][0] + 5, 100]     # shoulders above the eyes
    p.kps[6] = [p.kps[0][0] - 5, 100]
    assert not is_real_person(p, cfg)


def test_shoulders_too_narrow_rejected():
    p = make_person()
    p.kps[5][0] = p.kps[0][0] + 5
    p.kps[6][0] = p.kps[0][0] - 5
    assert not is_real_person(p, cfg)


def test_head_turned_sideways_is_not_facing():
    assert not is_facing_screen(make_person(nose_dx=28), cfg)


def test_hidden_nose_is_not_a_person():
    p = make_person()
    p.confs[0] = 0.1
    assert not is_facing_screen(p, cfg)


def test_one_ear_only_means_profile():
    p = make_person()
    p.confs[3], p.confs[4] = 0.95, 0.1
    assert not is_facing_screen(p, cfg)


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-6
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
