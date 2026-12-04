import numpy as np
from omegaconf import OmegaConf
import pytest

from britekit.commands import embed
from britekit.core import config_loader, predictor, util
from britekit.core.base_config import BaseConfig
from britekit.training_db.training_db import TrainingDatabase


@pytest.mark.parametrize("device,expected", [("cpu", "cpu:0"), ("cuda", "cuda")])
def test_embed_uses_pytorch_and_stores_vectors(tmp_path, monkeypatch, device, expected):
    cfg = OmegaConf.structured(BaseConfig())
    cfg.audio.spec_height = 2
    cfg.audio.spec_width = 2
    cfg.misc.search_ckpt_path = "unused.ckpt"
    monkeypatch.setattr(config_loader, "_base_config", cfg)
    monkeypatch.setattr(util, "get_device", lambda: device)
    seen = []

    class FakePredictor:
        def __init__(self, path, device=None):
            seen.append((path, device))

        def get_embeddings(self, batch):
            assert batch.shape == (1, 1, 2, 2)
            return np.array([[1, 2]], dtype=np.float32)

    monkeypatch.setattr(predictor, "Predictor", FakePredictor)
    path = str(tmp_path / "training.db")
    with TrainingDatabase(path) as db:
        category = db.insert_category("Birds")
        cls = db.insert_class(category, "Test bird", code="TEST")
        source = db.insert_source("test")
        recording = db.insert_recording(source, "one.wav", "/one.wav", 3)
        segment = db.insert_segment(recording, 0)
        db.insert_segment_class(segment, cls)
        group = db.get_specgroup({"Name": "default"})[0].id
        db.insert_specvalue(util.compress_spectrogram(np.ones((2, 2))), group, segment)
    embed(db_path=path, class_name="Test bird")
    assert seen == [("unused.ckpt", expected)]
    with TrainingDatabase(path) as db:
        record = db.get_spectrogram_by_class("Test bird", include_embedding=True)[0]
        assert record.embedding is not None
        import zlib

        np.testing.assert_array_equal(
            np.frombuffer(zlib.decompress(record.embedding), dtype=np.float32), [1, 2]
        )
