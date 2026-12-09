import numpy as np
import pytest

from privacy_guard.analyzer import PersonAnalyzer
from privacy_guard.config import Config
from privacy_guard.recognition import OwnerProfile
from tests.helpers import FakeEmbedder, make_person, unit

FRAME = np.zeros((480, 640, 3), np.uint8)
OWNER_VEC = unit(np.eye(512)[0])
STRANGER_VEC = unit(np.eye(512)[1])


def enrolled(vec, cfg=None):
    cfg = cfg or Config(use_enrollment=True)
    owner = OwnerProfile.from_embeddings([OWNER_VEC, OWNER_VEC])
    return PersonAnalyzer(cfg, embedder=FakeEmbedder(vec), owner=owner)


def test_enrolled_mode_requires_owner():
    with pytest.raises(ValueError):
        PersonAnalyzer(Config(use_enrollment=True))


def test_owner_is_not_an_intruder():
    v = enrolled(OWNER_VEC).analyze_all(FRAME, [make_person()], 0.0)[0]
    assert not v.intruder and v.label.startswith("OWNER")


def test_stranger_looking_is_an_intruder():
    v = enrolled(STRANGER_VEC).analyze_all(FRAME, [make_person()], 0.0)[0]
    assert v.intruder and v.label.startswith("INTRUDER")


def test_closer_stranger_does_not_steal_owner_role():
    """The old bug: whoever is biggest was 'you'. Now identity decides, not size."""
    analyzer = enrolled(STRANGER_VEC)
    big_stranger = make_person(cx=200, eye_px=70)
    v = analyzer.analyze_all(FRAME, [big_stranger], 0.0)[0]
    assert v.intruder


def test_far_person_is_ignored():
    far = make_person(eye_px=15)      # ~210 cm
    v = enrolled(STRANGER_VEC).analyze_all(FRAME, [far], 0.0)[0]
    assert not v.intruder and "far" in v.label


def test_hand_like_detection_is_ignored():
    v = enrolled(STRANGER_VEC).analyze_all(FRAME, [make_person(with_shoulders=False)], 0.0)[0]
    assert not v.intruder and v.label == "ignored"


def test_person_not_facing_screen_is_harmless():
    v = enrolled(STRANGER_VEC).analyze_all(FRAME, [make_person(nose_dx=28)], 0.0)[0]
    assert not v.intruder and v.label == "not looking"


def test_owner_sticky_keeps_you_safe_when_score_dips():
    """A hand over your chin lowers the face score for a moment; you must not become an intruder."""
    cfg = Config(use_enrollment=True, owner_threshold=0.35)
    mid = unit(OWNER_VEC * 0.25 + STRANGER_VEC * 0.97)      # similarity ~0.25: below threshold, above sticky min
    owner = OwnerProfile.from_embeddings([OWNER_VEC])
    embedder = FakeEmbedder(OWNER_VEC)
    analyzer = PersonAnalyzer(cfg, embedder=embedder, owner=owner)
    p = make_person()
    assert not analyzer.analyze_all(FRAME, [p], 0.0)[0].intruder      # confirmed as owner
    embedder.vec = mid
    v = analyzer.analyze_all(FRAME, [p], 1.0)[0]                      # score dips, same place, 1 s later
    assert not v.intruder and v.label.endswith("~")
    v = analyzer.analyze_all(FRAME, [p], 10.0)[0]                     # long after: sticky expired
    assert v.intruder


def test_direct_mode_biggest_is_you_others_looking_are_intruders():
    analyzer = PersonAnalyzer(Config(use_enrollment=False))
    me, other = make_person(cx=200, eye_px=60), make_person(cx=480, eye_px=45)
    v = analyzer.analyze_all(FRAME, [me, other], 0.0)
    assert v[0].label == "YOU" and not v[0].intruder
    assert v[1].intruder and v[1].label == "LOOKING"


def test_direct_mode_far_other_is_ignored():
    analyzer = PersonAnalyzer(Config(use_enrollment=False))
    v = analyzer.analyze_all(FRAME, [make_person(cx=200, eye_px=60), make_person(cx=480, eye_px=15)], 0.0)
    assert not v[1].intruder and "far" in v[1].label
