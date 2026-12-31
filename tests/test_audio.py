#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np

from britekit.core import audio, plot
from britekit.core.config_loader import get_config

recording_path = str(Path("tests") / "recordings")
plot_path = str(Path("tests") / "plots")
os.makedirs(plot_path, exist_ok=True)


def test_audio_main():
    cfg = get_config()
    _audio = audio.Audio()
    _audio.load(str(Path(recording_path) / "CommonYellowthroat.mp3"))

    specs, _ = _audio.get_spectrograms([0])
    assert len(specs) == 1
    assert specs[0].shape == (cfg.audio.spec_height, cfg.audio.spec_width)

    # plot it to allow manual check
    plot.plot_spec(
        specs[0], str(Path(plot_path) / "CommonYellowthroat.jpeg"), show_dims=True
    )


def test_low_band():
    cfg = get_config()

    # have to set audio parameters before creating audio object
    cfg.audio.spec_height = 64
    cfg.audio.freq_scale = "linear"
    cfg.audio.min_freq = 20
    cfg.audio.max_freq = 200
    _audio = audio.Audio()

    _audio.load(str(Path(recording_path) / "RuffedGrouse.mp3"))
    specs, _ = _audio.get_spectrograms([0])
    assert len(specs) == 1
    assert specs[0].shape == (cfg.audio.spec_height, cfg.audio.spec_width)

    # plot it to allow manual check
    plot.plot_spec(specs[0], str(Path(plot_path) / "RuffedGrouse.jpeg"), show_dims=True)


def test_load_records_errors_and_clears_stale_error(monkeypatch):
    _audio = audio.Audio()

    def fail_load(*args, **kwargs):
        raise RuntimeError("decoder unavailable")

    monkeypatch.setattr(audio, "_decode_audio", fail_load)
    signal, _ = _audio.load("broken.mp3")
    assert signal is None
    assert _audio.load_error == "decoder unavailable"

    monkeypatch.setattr(
        audio,
        "_decode_audio",
        lambda *args, **kwargs: (
            np.zeros((1, _audio.cfg.audio.sampling_rate), dtype=np.float32),
            _audio.cfg.audio.sampling_rate,
        ),
    )
    signal, _ = _audio.load("working.wav")
    assert signal is not None
    assert _audio.load_error is None


def test_load_records_invalid_path_error():
    _audio = audio.Audio()

    signal, _ = _audio.load("")

    assert signal is None
    assert _audio.load_error == "Invalid path provided: "


def test_pyav_decoder_returns_channel_first_float32():
    signal, sampling_rate = audio._decode_audio(
        str(Path(recording_path) / "RuffedGrouse.mp3")
    )

    assert sampling_rate == 44_100
    assert signal.dtype == np.float32
    assert signal.ndim == 2
    assert signal.shape[0] == 2
    assert signal.shape[1] > sampling_rate


def test_optional_stereo_channel_is_recording_local(monkeypatch):
    from britekit.core.base_config import BaseConfig

    cfg = BaseConfig()
    cfg.audio.choose_channel = True
    source = audio.Audio(device="cpu", cfg=cfg)
    monkeypatch.setattr(source, "_choose_channel", lambda left, right: right)
    rng = np.random.default_rng(2)
    a, b = rng.uniform(-0.5, 0.5, (2, 1000)).astype(np.float32)

    def load(*sides, keep=True):
        source.load(
            "example.wav",
            decoded_audio=(np.stack(sides), source.sampling_rate),
            keep_alternate=keep,
        )
        assert source.load_error is None
        return source.signal

    np.testing.assert_array_equal(load(a, b), b)
    np.testing.assert_array_equal(source.alternate.signal, a)
    source.alternate.cached = np.ones(2)
    assert source.cached is None
    for bad in (np.zeros_like(a), np.sign(a), b, -b, 0.5 * b):
        np.testing.assert_array_equal(load(bad, b), b)
        assert source.alternate is None
    np.testing.assert_array_equal(load(a, np.zeros_like(a)), a)
    assert source.alternate is None
    np.testing.assert_array_equal(load(a, b, keep=False), b)
    assert source.alternate is None
    load(a, b)
    np.testing.assert_array_equal(load(a), a)
    assert source.alternate is None
    cfg.audio.choose_channel = False
    np.testing.assert_allclose(load(a, b), (a + b) / 2)
    assert source.alternate is None


def test_source_duration_preserves_native_samples_across_resampling():
    from britekit.core.base_config import BaseConfig

    cfg = BaseConfig()
    cfg.audio.sampling_rate = 32000
    decoder = audio.Audio(cfg=cfg)
    samples = np.zeros((1, 44101), dtype=np.float32)
    signal, _ = decoder.load("sample.wav", decoded_audio=(samples, 44100))
    assert signal is not None
    assert decoder.source_duration == 44101 / 44100
    assert decoder.seconds() > decoder.source_duration
