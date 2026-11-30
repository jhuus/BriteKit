import numpy as np
import pytest

from britekit.core.base_config import BaseConfig
from britekit.core.config_loader import set_base_config
from britekit.core.reextractor import Reextractor
from britekit.training_db.training_db import TrainingDatabase


@pytest.mark.parametrize("class_names", ["Bird A\nBird B\n", "Bird A\nBird A\n"])
def test_class_list_extracts_each_recording_once(tmp_path, monkeypatch, class_names):
    config = BaseConfig()
    set_base_config(config)
    loads = []

    class FakeAudio:
        def load(self, path):
            loads.append(path)

        def iter_spectrogram_batches(self, offsets):
            yield [(i, np.ones((2, 4), dtype=np.float32)) for i in range(len(offsets))]

    monkeypatch.setattr("britekit.core.audio.Audio", FakeAudio)
    db_path = str(tmp_path / "training.db")
    recording_path = tmp_path / "recording.wav"
    recording_path.touch()
    classes_path = tmp_path / "classes.csv"
    classes_path.write_text("Name\n" + class_names)
    try:
        with TrainingDatabase(db_path) as db:
            category_id = db.insert_category("Birds")
            class_ids = [
                db.insert_class(category_id, name) for name in ("Bird A", "Bird B")
            ]
            source_id = db.insert_source("Test")
            recording_id = db.insert_recording(
                source_id, recording_path.name, str(recording_path)
            )
            segment_ids = [db.insert_segment(recording_id, offset) for offset in (0, 5)]
            for segment_id in segment_ids:
                for class_id in class_ids:
                    db.insert_segment_class(segment_id, class_id)

        reextractor = Reextractor(
            db_path=db_path, classes_path=str(classes_path), spec_group="__temp__"
        )
        # A second trial must also replace the group successfully.
        for _ in range(2):
            reextractor.run(quiet=True)
            with TrainingDatabase(db_path) as db:
                values = db.get_specvalue()
                assert sorted(value.segment_id for value in values) == segment_ids
                assert db.get_segment_class_count() == 4
        assert loads == [str(recording_path)] * 2
    finally:
        set_base_config(BaseConfig())


@pytest.mark.parametrize("freq_scale", ["linear", "log", "mel"])
def test_batched_spectrograms_match_individual_windows(freq_scale):
    from britekit.core.audio import Audio

    config = BaseConfig()
    config.audio.freq_scale = freq_scale
    audio = Audio(device="cpu", cfg=config)
    duration = config.audio.spec_duration
    audio.signal = np.random.default_rng(9).standard_normal(
        int(4 * duration * config.audio.sampling_rate), dtype=np.float32
    )
    offsets = [10 * duration, 0, duration, 3.5 * duration]
    expected, _ = audio.get_spectrograms(offsets, convert_to_db=False)
    batches = audio.iter_spectrogram_batches(offsets, batch_size=3)
    actual = dict(pair for batch in batches for pair in batch)

    assert list(actual) == [1, 2, 3]
    np.testing.assert_allclose(np.stack(list(actual.values())), expected, atol=1e-6)


def test_single_class_replaces_only_selected_recording_values(tmp_path, monkeypatch):
    class FakeAudio:
        def load(self, path):
            pass

        def iter_spectrogram_batches(self, offsets):
            yield [(1, np.ones((2, 4), dtype=np.float32))]

    monkeypatch.setattr("britekit.core.audio.Audio", FakeAudio)
    recording_path = tmp_path / "recording.wav"
    recording_path.touch()
    db_path = str(tmp_path / "training.db")
    with TrainingDatabase(db_path) as db:
        category_id = db.insert_category("Birds")
        class_id = db.insert_class(category_id, "Bird A")
        source_id = db.insert_source("Test")
        selected = db.insert_recording(source_id, "selected.wav", str(recording_path))
        other = db.insert_recording(source_id, "other.wav", str(recording_path))
        first = db.insert_segment(selected, 1)
        second = db.insert_segment(selected, 2)
        untouched = db.insert_segment(other, 0)
        db.insert_segment_class(first, class_id)
        group = db.get_specgroup({"Name": "default"})[0].id
        for segment_id in (first, second, untouched):
            db.insert_specvalue(b"old", group, segment_id)

    Reextractor(db_path=db_path, class_name="Bird A", offset=0.5).run(quiet=True)

    with TrainingDatabase(db_path) as db:
        values = {row.segment_id: row.value for row in db.get_specvalue()}
        assert set(values) == {second, untouched}
        assert values[second] != b"old"
        assert values[untouched] == b"old"
        assert [row.offset for row in db.get_segment({"RecordingID": selected})] == [
            1,
            2.5,
        ]
