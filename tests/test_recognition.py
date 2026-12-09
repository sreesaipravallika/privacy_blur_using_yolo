import numpy as np
import pytest

from privacy_guard.paths import EMBEDDING_MODEL_PATH
from privacy_guard.recognition import FaceEmbedder, OwnerProfile, align_face
from tests.helpers import make_person, unit


def test_owner_profile_score_and_save_roundtrip(tmp_path):
    a, b = unit(np.eye(512)[0]), unit(np.eye(512)[1])
    profile = OwnerProfile.from_embeddings([a, a])
    assert profile.score(a) > 0.99
    assert profile.score(b) < 0.05
    f = tmp_path / "owner.npy"
    profile.save(f)
    loaded = OwnerProfile.load(f)
    assert abs(loaded.score(a) - profile.score(a)) < 1e-6


def test_load_missing_owner_returns_none(tmp_path):
    assert OwnerProfile.load(tmp_path / "nope.npy") is None


def test_alignment_output_shape():
    frame = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype("uint8")
    aligned = align_face(frame, make_person().kps)
    assert aligned.shape == (112, 112, 3)


@pytest.mark.skipif(not EMBEDDING_MODEL_PATH.exists(), reason="face model not downloaded yet")
def test_embedder_outputs_normalised_512d_vector():
    emb = FaceEmbedder().embed_aligned((np.random.default_rng(1).random((112, 112, 3)) * 255).astype("uint8"))
    assert emb.shape == (512,)
    assert abs(np.linalg.norm(emb) - 1.0) < 1e-4
