#!/usr/bin/env python3

from __future__ import annotations

# Defer some imports to improve initialization performance.
import logging
from copy import copy
from functools import lru_cache
from os import PathLike
from typing import TYPE_CHECKING, Any, Optional

from britekit.core.base_config import BaseConfig
from britekit.core.config_loader import get_config
from britekit.core.util import get_device

if TYPE_CHECKING:
    import numpy as np

# suppress some torchaudio and librosa warnings
import warnings

warnings.filterwarnings("ignore", message=".*TorchCodec.*|.*StreamingMediaDecoder.*")
warnings.filterwarnings("ignore", message=".*librosa.core.audio.__audioread_load.*")
warnings.filterwarnings("ignore", message=".*PySoundFile failed.*")


def _decode_audio_frames(container, stream, path: str):
    """Keep the decoded prefix on invalid audio data; discard everything after it."""
    import av

    seen_samples = False
    decoded_seconds = 0.0
    try:
        for packet in container.demux(stream):
            frames = packet.decode()
            for frame in frames:
                seen_samples = seen_samples or frame.samples > 0
                if frame.sample_rate:
                    decoded_seconds += frame.samples / frame.sample_rate
                yield frame
    except av.error.InvalidDataError as error:
        if not seen_samples:
            raise
        # Do not decode or flush further packets: retaining later frames could
        # join audio across a gap and shift detection timestamps.
        logging.warning(
            "Truncated audio from %s after %.3f s of decoded audio; "
            "discarded the damaged packet and all remaining audio: %s",
            path,
            decoded_seconds,
            error,
        )


@lru_cache(maxsize=1)
def _get_torchcodec_decoder():
    """Cache native runtime availability, including incompatible Torch/FFmpeg builds."""
    try:
        import torch

        # TorchCodec 0.17 needs the PyTorch 2.11 stable ABI. Windows can show
        # a modal DLL error before Python can catch an incompatible import.
        if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 11):
            logging.debug("PyTorch %s: using PyAV audio decoding", torch.__version__)
            return None

        from torchcodec.decoders import AudioDecoder

        return AudioDecoder
    except Exception:
        logging.debug(
            "TorchCodec unavailable; using PyAV audio decoding", exc_info=True
        )
        return None


def _decode_audio(path: str):
    """Prefer bulk decoding, retaining PyAV's recovery and error behavior."""
    decoder = _get_torchcodec_decoder()
    if decoder is not None:
        try:
            import av
            import numpy as np

            # Match the previous first-audio-stream policy, rather than FFmpeg's
            # best-stream selection (which can choose a different recording).
            with av.open(path, metadata_errors="replace") as container:
                stream = next(iter(container.streams.audio), None)
                if stream is None:
                    raise ValueError(f"No audio stream found in {path}")
                stream_index = stream.index

            samples = decoder(path, stream_index=stream_index).get_all_samples()
            signal = np.ascontiguousarray(samples.data.numpy(), dtype=np.float32)
            rate = int(samples.sample_rate)
            if signal.ndim != 2 or not all(signal.shape) or rate <= 0:
                raise ValueError(f"No audio samples found in {path}")
            return signal, rate
        except Exception:
            # TorchCodec rejects some damaged files that PyAV can salvage. Let
            # PyAV retain only the prefix before the first invalid packet; do
            # not concatenate audio across a damaged section or shift timestamps.
            logging.debug("Retrying %s with PyAV audio recovery", path, exc_info=True)

    return _decode_audio_pyav(path)


def decode_audio(path: str | PathLike[str]) -> tuple[np.ndarray, int]:
    """Read channel-first float32 PCM at its original sample rate."""
    return _decode_audio(str(path))


def _decode_audio_pyav(path: str):
    """Decode an audio stream through PyAV as channel-first float32 PCM."""
    import av
    import numpy as np

    chunks: list[Any] = []
    sampling_rate = None
    resampler = None
    # Legacy metadata encodings must not prevent decoding valid audio samples.
    with av.open(path, metadata_errors="replace") as container:
        stream = next(iter(container.streams.audio), None)
        if stream is None:
            raise ValueError(f"No audio stream found in {path}")
        for frame in _decode_audio_frames(container, stream, path):
            if resampler is None:
                sampling_rate = frame.sample_rate
                if sampling_rate is None:
                    raise ValueError(f"Audio stream has no sampling rate: {path}")
                resampler = av.AudioResampler(
                    format="fltp",
                    layout=frame.layout.name,
                    rate=sampling_rate,
                )
            chunks.extend(
                converted.to_ndarray() for converted in resampler.resample(frame)
            )
        if resampler is not None:
            chunks.extend(
                converted.to_ndarray() for converted in resampler.resample(None)
            )
    if sampling_rate is None or not chunks:
        raise ValueError(f"No audio samples found in {path}")
    return np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32), int(
        sampling_rate
    )


def load_audio(path, sr):
    """Fast audio load for general use."""

    import torchaudio as ta  # faster than librosa
    import numpy as np

    try:
        # Load (channels, samples), float32
        signal, sr0 = ta.load(path)

        # Resample if needed
        if sr0 != sr:
            signal = ta.functional.resample(signal, sr0, sr)

        # Make it mono
        signal = signal.numpy()
        if signal.ndim == 2:
            signal = signal.mean(axis=0)

        # Ensure 1D float32
        signal = np.asarray(signal, dtype=np.float32)

    except Exception as e:
        logging.error(f"Caught exception in audio load of {path}: {e}")
        return None

    return signal


class Audio:
    """
    Provide methods for reading audio recordings and creating spectrograms.

    Attributes:
        device (str, optional): Device supported by pytorch ('cuda', 'cpu' or 'mps')
        cfg (optional): BaseConfig to use.
    """

    def __init__(self, device: Optional[str] = None, cfg: Optional[BaseConfig] = None):
        if device is None:
            self.device = get_device()
        else:
            self.device = device

        self.linear_transform_cache: dict[tuple, Any] = {}
        self.use_sparse_mel = False
        self.mel_transform_cache: dict[tuple, Any] = {}
        self.log2_filterbank_cache: dict[tuple, Any] = {}

        self.cached = None
        self.cached_freq_scale = None
        self.path = None
        self.signal: Any = None
        self.source_duration: float | None = None
        self.alternate: Optional[Audio] = None
        self.load_error: Optional[str] = None
        self.set_config(cfg)
        self.sampling_rate = self.cfg.audio.sampling_rate  # in case resampling needed

        # Suppress debug logging in librosa etc.
        for logger_name in ["librosa", "audioread", "soundfile", "numba"]:
            logging.getLogger(logger_name).setLevel(logging.WARNING)

    def set_config(self, cfg: Optional[BaseConfig] = None, resample: bool = True):
        """
        Set or update the audio configuration for spectrogram generation.

        This method configures the audio processing parameters including sampling rate,
        window length, frequency scales, and transforms. It should be called before
        generating spectrograms to ensure proper configuration.

        The main bottleneck in audio processing is the load function. We often want to
        generate spectrograms of different forms from the same audio, so it's best to
        only load it once. This can be accomplished by calling set_config to update
        spectrogram config before calling get_spectrograms with new settings.

        If max_frequency is changing, it is best to start with the highest frequency,
        so we downsample rather than upsampling.

        Args:
        - cfg (Optional[BaseConfig]): Configuration object. If None, uses default config.
        - resample (bool): If true and sampling rate has changed, resample the audio.
        """
        import torch
        import torchaudio as ta

        if cfg is None:
            self.cfg = get_config()
        else:
            self.cfg = cfg

        # convert window length from seconds to frames;
        # defining it in seconds retains temporal and frequency
        # resolution when sampling rate changes
        self.win_length = int(self.cfg.audio.win_length * self.cfg.audio.sampling_rate)

        if self.cfg.audio.n_fft is None:
            # n_fft = win_length is too low in some cases, so use 2x as a default;
            # that's usually more than necessary, but you can override it if you want
            self.n_fft = 2 * self.win_length
        else:
            self.n_fft = self.cfg.audio.n_fft

        self.cached = None  # invalidate cache when config changes
        self.cached_freq_scale = None

        if (
            resample
            and self.signal is not None
            and self.sampling_rate != self.cfg.audio.sampling_rate
        ):
            logging.debug(
                "Audio::set_config resample from %d to %d",
                self.sampling_rate,
                self.cfg.audio.sampling_rate,
            )

            signal = ta.functional.resample(
                torch.from_numpy(self.signal),
                self.sampling_rate,
                self.cfg.audio.sampling_rate,
            )
            self.signal = signal.cpu().numpy()

        self.sampling_rate = self.cfg.audio.sampling_rate

        logging.debug(
            "Audio::set_config sr=%d, win=%d, duration=%.2f, height=%d, width=%d",
            self.sampling_rate,
            self.win_length,
            self.cfg.audio.spec_duration,
            self.cfg.audio.spec_height,
            self.cfg.audio.spec_width,
        )

        # cache transforms and filterbanks for performance
        key = (
            self.sampling_rate,
            self.win_length,
            self.cfg.audio.spec_duration,
            self.cfg.audio.spec_height,
            self.cfg.audio.spec_width,
            self.cfg.audio.mel_norm,
            self.n_fft,
            self.cfg.audio.power,
            self.cfg.audio.min_freq,
            self.cfg.audio.max_freq,
            self.cfg.audio.log_freq_gain,
        )

        if key in self.linear_transform_cache:
            self.linear_transform = self.linear_transform_cache[key]
        else:

            self.linear_transform = ta.transforms.Spectrogram(
                n_fft=self.n_fft,
                win_length=self.win_length,
                hop_length=int(
                    self.cfg.audio.spec_duration
                    * self.sampling_rate
                    / self.cfg.audio.spec_width
                ),
                power=self.cfg.audio.power,
            ).to(self.device)
            self.linear_transform_cache[key] = self.linear_transform

        if key in self.log2_filterbank_cache:
            self.log2_filterbank = self.log2_filterbank_cache[key]
        else:
            self.log2_filterbank = self._make_log2_filterbank()
            self.log2_filterbank_cache[key] = self.log2_filterbank

        self._mel_matrix: Any = None
        # previous transforms are needed in choose_channel, but mel may not be needed
        if self.cfg.audio.freq_scale == "mel":
            if key in self.mel_transform_cache:
                self.mel_transform = self.mel_transform_cache[key]
            else:
                self.mel_transform = ta.transforms.MelSpectrogram(
                    sample_rate=self.sampling_rate,
                    n_fft=self.n_fft,
                    win_length=self.win_length,
                    hop_length=int(
                        self.cfg.audio.spec_duration
                        * self.sampling_rate
                        / self.cfg.audio.spec_width
                    ),
                    f_min=self.cfg.audio.min_freq,
                    f_max=self.cfg.audio.max_freq,
                    n_mels=self.cfg.audio.spec_height,
                    power=self.cfg.audio.power,
                    norm=self.cfg.audio.mel_norm,
                ).to(self.device)
                self.mel_transform_cache[key] = self.mel_transform

    def load(
        self,
        path,
        *,
        decoded_audio: tuple[np.ndarray, int] | None = None,
        keep_alternate: bool = False,
    ):
        """
        Load audio from the given recording file.

        Loads an audio file and stores it in the Audio object for subsequent
        spectrogram generation. Supports both mono and stereo recordings.
        For stereo recordings, can automatically choose the cleaner channel
        if choose_channel is enabled in the configuration.

        Args:
        - path (str): Path to the audio recording file.
        - decoded_audio: Optional channel-first PCM and sample rate from decode_audio.
        - keep_alternate: When choosing between two usable, distinct channels,
          store the other one in self.alternate until the next load.

        Returns:
            tuple: (signal, sampling_rate) where:
                - signal: The loaded audio signal as numpy array
                - sampling_rate: The sampling rate (should equal cfg.audio.sampling_rate)

        Note:
            If loading fails, signal will be None and an error will be logged.
        """
        import librosa
        import numpy as np

        self.load_error = None
        self.source_duration = None
        self.alternate = None

        if not path or not isinstance(path, str):
            self.load_error = f"Invalid path provided: {path}"
            logging.error(self.load_error)
            return None, self.cfg.audio.sampling_rate

        try:
            self.path = path
            self.cached = None  # invalidate cache when loading new file
            self.cached_freq_scale = None
            logging.debug("Audio::load processing %s", path)

            signal, source_rate = (
                decode_audio(path) if decoded_audio is None else decoded_audio
            )
            # Resampling may round up by one sample. Preserve the input boundary.
            self.source_duration = signal.shape[-1] / source_rate
            if not self.cfg.audio.choose_channel:
                signal = signal.mean(axis=0)
            if source_rate != self.cfg.audio.sampling_rate:
                signal = librosa.resample(
                    signal,
                    orig_sr=source_rate,
                    target_sr=self.cfg.audio.sampling_rate,
                    res_type="soxr_hq",
                    axis=-1,
                )
            if self.cfg.audio.choose_channel:
                if signal.shape[0] == 2:
                    signal = self._stereo_signal(signal, keep_alternate)
                elif signal.shape[0] == 1:
                    signal = signal[0]
            self.signal = signal

            # Ensure float32
            self.signal = np.asarray(self.signal, dtype=np.float32)

        except Exception as e:
            self.signal = None
            self.path = None
            self.load_error = str(e)
            logging.error(f"Caught exception in audio load of {path}: {e}")

        return self.signal, self.sampling_rate

    def get_spectrograms(
        self,
        start_times: list[float],
        spec_duration: Optional[float] = None,
        freq_scale: Optional[str] = None,
        decibels: Optional[float] = None,
        top_db: Optional[int] = None,
        db_power: Optional[float] = None,
        skip_cache: bool = False,
        convert_to_db: Optional[bool] = None,
    ):
        """
        Generate normalized and unnormalized spectrograms for specified time offsets.

        Creates spectrograms from the loaded audio signal at the specified start times.
        Supports different frequency scales (linear, log, mel) and optional decibel conversion.
        Returns both normalized (0-1 range) and unnormalized versions of the spectrograms.

        Args:
        - convert_to_db (Optional[bool]): Convert normalized linear features with
            the same transform used after training augmentation. Defaults to
            cfg.audio.convert_to_db; incompatible with legacy decibels=True.
            Conversion is per requested segment; only linear features are cached.
        - start_times (list[float]): List of start times in seconds from the beginning
            of the recording for each spectrogram.
        - spec_duration (Optional[float]): Length of each spectrogram in seconds.
            Defaults to cfg.audio.spec_duration.
        - freq_scale (Optional[str]): Frequency scale to use ('linear', 'log', 'mel').
            Defaults to cfg.audio.freq_scale.
        - decibels (Optional[float]): Whether to convert to decibels.
            Defaults to cfg.audio.decibels.
        - top_db (Optional[int]): Maximum decibel value for normalization.
            Defaults to cfg.audio.top_db.
        - db_power (Optional[float]): Exponent after normalization when convert_to_db
            is enabled; on raw dB in the legacy decibels path.
            Defaults to cfg.audio.db_power.

        Returns:
            tuple: (normalized_specs, unnormalized_specs) where:
                - normalized_specs: Spectrograms normalized to 0-1 range (torch.Tensor)
                - unnormalized_specs: Original spectrograms without normalization (torch.Tensor)

        Note:
            Returns (None, None) if no audio signal is loaded.
        """
        import numpy as np

        if self.signal is None:
            return None, None

        if spec_duration is not None and spec_duration <= 0:
            return None, None

        if self.seconds() < 0.5:
            return None, None  # likely to cause errors otherwise

        logging.debug("Audio::get_spectrograms start_times=%s", start_times)

        if spec_duration is None:
            # this is not the same as spec_duration=self.cfg.audio.spec_duration in the parameter list,
            # since self.cfg.audio.spec_duration can be modified after the parameter list is evaluated
            spec_duration = self.cfg.audio.spec_duration

        if freq_scale is None:
            freq_scale = self.cfg.audio.freq_scale

        convert = (
            self.cfg.audio.convert_to_db if convert_to_db is None else convert_to_db
        )
        if convert and (self.cfg.audio.decibels if decibels is None else decibels):
            raise ValueError("convert_to_db requires decibels=False")
        conversion_db_power = self.cfg.audio.db_power if db_power is None else db_power
        if convert:
            from britekit.core.audio_util import validate_db_power

            validate_db_power(conversion_db_power)
        conversion_top_db = self.cfg.audio.top_db if top_db is None else top_db
        if self.cfg.audio.use_spec_cache and not skip_cache:
            specs = self._get_spectrograms_cached(
                start_times, spec_duration, freq_scale, decibels, top_db, db_power
            )
        else:
            specs = self._get_spectrograms_sliced(
                start_times, spec_duration, freq_scale, decibels, top_db, db_power
            )

        # Handle empty specs list to prevent error
        if not specs or all(s is None for s in specs):
            return np.empty(0), np.empty(0)

        # Filter out None values and stack
        valid_specs = [s for s in specs if s is not None]
        if not valid_specs:
            return np.empty(0), np.empty(0)

        unnormalized_specs = np.stack(valid_specs, axis=0)
        normalized_specs = unnormalized_specs.copy()
        self._normalize(normalized_specs)
        if convert:
            from britekit.core.audio_util import convert_to_db as to_db, normalize_db

            unnormalized_specs = to_db(
                normalized_specs,
                self.cfg.audio.power,
                conversion_top_db,
                normalize=False,
            )
            normalized_specs = normalize_db(
                unnormalized_specs,
                db_power=conversion_db_power,
            )
        return normalized_specs, unnormalized_specs

    def _get_spectrograms_sliced(
        self,
        start_times,
        spec_duration,
        freq_scale,
        decibels,
        top_db,
        db_power,
        *,
        batch=False,
    ):
        """Generate spectrograms by slicing signal first, then computing spectrogram per slice."""
        import numpy as np

        if decibels is None:
            decibels = self.cfg.audio.decibels
        if top_db is None:
            top_db = self.cfg.audio.top_db
        if db_power is None:
            db_power = self.cfg.audio.db_power

        specs: list[Any] = [None] * len(start_times)
        slices: dict[int, list] = {}
        sr = self.cfg.audio.sampling_rate
        target_width = int(
            spec_duration * self.cfg.audio.spec_width / self.cfg.audio.spec_duration
        )
        spec_height = self.cfg.audio.spec_height
        for i, offset in enumerate(start_times):
            end_sample = int((offset + spec_duration) * sr)
            if end_sample > 0 and int(offset * sr) < len(self.signal):
                start_sample = int(offset * sr)
                pad_samples = max(0, -start_sample)
                start_sample = max(0, start_sample)
                signal_slice = self.signal[start_sample:end_sample]
                if pad_samples > 0:
                    signal_slice = np.concatenate(
                        [np.zeros(pad_samples, dtype=np.float32), signal_slice]
                    )

                # Skip slices too short for STFT
                if signal_slice.shape[0] < 2 * self.win_length:
                    continue

                if batch:
                    slices.setdefault(len(signal_slice), []).append((i, signal_slice))
                else:
                    specs[i] = self._get_raw_spectrogram(
                        signal_slice, freq_scale=freq_scale, decibels=False
                    )

        # Equal lengths keep each segment's STFT padding independent, including
        # short tails.
        for group in slices.values():
            indices, waveforms = zip(*group)
            results = self._compute_spectrogram_batch(np.stack(waveforms), freq_scale)
            for i, spec in zip(indices, results):
                specs[i] = spec

        for i, spec in enumerate(specs):
            if spec is not None:
                spec = spec[:spec_height, :target_width]
                if spec.shape[1] < target_width:
                    spec = np.pad(
                        spec,
                        ((0, 0), (0, target_width - spec.shape[1])),
                        "constant",
                        constant_values=0,
                    )

                if decibels:
                    import torch
                    import torchaudio as ta

                    t = torch.from_numpy(spec).unsqueeze(0)
                    t = ta.transforms.AmplitudeToDB(stype="power", top_db=top_db)(t)
                    t = t**db_power
                    spec = t[0].numpy()

                specs[i] = spec
        return specs

    def iter_spectrogram_batches(self, offsets, batch_size=16):
        """Yield normalized (offset index, spectrogram) pairs for database storage."""
        import numpy as np

        if self.seconds() < 0.5:
            return
        cfg = self.cfg.audio
        for start in range(0, len(offsets), batch_size):
            batch_offsets = offsets[start : start + batch_size]
            args = (batch_offsets, cfg.spec_duration, cfg.freq_scale, None, None, None)
            if cfg.use_spec_cache:
                specs = self._get_spectrograms_cached(*args)
            else:
                specs = self._get_spectrograms_sliced(*args, batch=True)
            indices = [start + i for i, spec in enumerate(specs) if spec is not None]
            if indices:
                normalized = np.stack([spec for spec in specs if spec is not None])
                self._normalize(normalized)
                yield list(zip(indices, normalized))
            if cfg.use_spec_cache and len(specs) < len(batch_offsets):
                break

    def _get_spectrograms_cached(
        self, start_times, spec_duration, freq_scale, decibels, top_db, db_power
    ):
        """Generate spectrograms by computing one full spectrogram, then slicing it."""
        import numpy as np

        # Resolve dB params now so we can apply them per-slice after extracting from cache.
        # The cache always stores raw (pre-dB) values so the dB reference max is computed
        # from each individual slice, matching the behaviour of _get_spectrograms_sliced.
        if decibels is None:
            decibels = self.cfg.audio.decibels
        if top_db is None:
            top_db = self.cfg.audio.top_db
        if db_power is None:
            db_power = self.cfg.audio.db_power

        # Get one spectrogram for the whole recording, then split it up.
        # Set decibels=False since we call AmplitudeToDB below. That way
        # it uses the correct values for different offsets.
        if self.cached is None or self.cached_freq_scale != freq_scale:
            self.cached_freq_scale = freq_scale
            logging.debug("Audio::get_spectrograms generate spectrogram for recording")
            self.cached = self._get_raw_spectrogram(
                self.signal,
                freq_scale=freq_scale,
                decibels=False,
                chunked=True,
            )
        else:
            logging.debug("Audio::get_spectrograms reuse cached spectrogram")

        frames_per_sec = self.cfg.audio.spec_width / self.cfg.audio.spec_duration
        specs = []
        for i, offset in enumerate(start_times):
            start_frame = int(offset * frames_per_sec)
            end_frame = int((offset + spec_duration) * frames_per_sec)
            pad_frames = max(0, -start_frame)
            start_frame = max(0, start_frame)
            end_frame = min(end_frame, self.cached.shape[1])
            # Leading windows intentionally include silence before the recording.
            # Count that padding so a 0.5-second first window does not discard
            # every subsequent window (and the model assigned to this offset).
            if (
                end_frame <= start_frame
                or end_frame - start_frame + pad_frames < frames_per_sec
            ):
                break  # retain the minimum-length check for short trailing windows

            if start_frame < self.cached.shape[1]:
                spec = self.cached[:, start_frame:end_frame]
                if pad_frames > 0:
                    spec = np.concatenate(
                        [np.zeros((spec.shape[0], pad_frames), dtype=spec.dtype), spec],
                        axis=1,
                    )
                target_width = int(spec_duration * frames_per_sec)
                if spec.shape[1] > target_width:
                    spec = spec[:, :target_width]
                elif spec.shape[1] < target_width:
                    pad_width = target_width - spec.shape[1]
                    spec = np.pad(spec, ((0, 0), (0, pad_width)), mode="constant")

                if decibels:
                    import torch
                    import torchaudio as ta

                    t = torch.from_numpy(spec).unsqueeze(0)
                    t = ta.transforms.AmplitudeToDB(stype="power", top_db=top_db)(t)
                    t = t**db_power
                    spec = t[0].numpy()

                specs.append(spec)
        return specs

    def seconds(self):
        """
        Get the duration of the loaded audio signal in seconds.

        Returns:
            float: Duration of the signal in seconds, or 0 if no signal is loaded.
        """
        if self.signal is None or self.cfg.audio.sampling_rate == 0:
            return 0.0

        return self.signal_len() / self.cfg.audio.sampling_rate

    def signal_len(self):
        """
        Get the length of the loaded audio signal in samples.

        Returns:
            int: Number of samples in the signal, or 0 if no signal is loaded.
        """
        return 0 if self.signal is None else len(self.signal)

    # =============================================================================
    # Private Helper Methods
    # =============================================================================

    def _make_log2_filterbank(self, bins_per_octave=12):
        import numpy as np
        import torch

        f_min = max(self.cfg.audio.min_freq, 1.0)  # prevent log2(0) exception
        f_max = self.cfg.audio.max_freq
        n_bins = self.cfg.audio.spec_height
        sr = self.cfg.audio.sampling_rate

        fft_freqs = np.linspace(0, sr / 2, self.n_fft // 2 + 1)
        fft_log2 = np.log2(fft_freqs + 1e-6)  # avoid log(0)

        log2_fmin = np.log2(f_min)
        log2_fmax = np.log2(f_max)
        log2_centers = np.linspace(log2_fmin, log2_fmax, n_bins)

        sigma_log2 = 1.0 / bins_per_octave  # 1 bin = 1/bins_per_octave octave

        filters = []
        for log_cf in log2_centers:
            # Gaussian filter in log2(f)
            weight = np.exp(-0.5 * ((fft_log2 - log_cf) / sigma_log2) ** 2)

            # Normalize per filter (contrast-preserving)
            weight /= np.sum(weight) + 1e-12

            # Boost power in higher frequencies, so more like mel scale;
            # increase log_freq_gain to increase the boost
            cf_hz = 2**log_cf
            gain = (cf_hz / f_min) ** self.cfg.audio.log_freq_gain
            weight *= gain

            filters.append(weight)

        filters = np.array(filters)
        return torch.tensor(filters, dtype=torch.float32).to(self.device)

    def _get_raw_spectrogram(
        self,
        signal,
        freq_scale: Optional[str] = None,
        decibels: Optional[float] = None,
        top_db: Optional[float] = None,
        db_power: Optional[float] = None,
        chunked: bool = False,
    ):
        """Generate spectrogram from signal.

        Args:
            signal: Audio signal as numpy array
            freq_scale: Frequency scale ('linear', 'log', 'mel')
            decibels: Whether to convert to decibels
            top_db: Maximum decibel value
            db_power: Power to apply after dB conversion
            chunked: If True, process long recordings in chunks to avoid CUDA memory errors
        """
        import torch
        import torchaudio as ta
        import numpy as np

        if freq_scale is None:
            freq_scale = self.cfg.audio.freq_scale

        assert freq_scale in {"linear", "log", "mel"}

        if decibels is None:
            decibels = self.cfg.audio.decibels

        if top_db is None:
            top_db = self.cfg.audio.top_db

        if db_power is None:
            db_power = self.cfg.audio.db_power

        if chunked:
            # Process in chunks for proper edge handling at chunk boundaries.
            # Each chunk is computed independently, then concatenated.
            chunk_duration = (
                self.cfg.audio.chunks_per_spec * self.cfg.audio.spec_duration
            )
            chunk_samples = int(chunk_duration * self.cfg.audio.sampling_rate)
            min_samples = self.n_fft  # minimum for STFT (n_fft)

            if signal.shape[0] <= chunk_samples:
                spec = self._compute_spectrogram_chunk(signal, freq_scale)
            else:
                chunks = []
                for start in range(0, signal.shape[0], chunk_samples):
                    end = min(start + chunk_samples, signal.shape[0])
                    chunk_signal = signal[start:end]

                    # Skip chunks too short for STFT
                    if chunk_signal.shape[0] < min_samples:
                        continue

                    chunk_spec = self._compute_spectrogram_chunk(
                        chunk_signal, freq_scale
                    )
                    # Truncate to chunks_per_spec * spec_width to match sliced mode behavior
                    chunk_width = (
                        self.cfg.audio.chunks_per_spec * self.cfg.audio.spec_width
                    )
                    chunk_spec = chunk_spec[:, :chunk_width]
                    chunks.append(chunk_spec)
                    del chunk_spec
                    # Reuse freed CUDA blocks across chunks and concurrent models.
                    # Flushing the shared cache forces synchronizing allocations.

                spec = np.concatenate(chunks, axis=1)
        else:
            spec = self._compute_spectrogram_chunk(signal, freq_scale)

        if decibels:
            # Apply dB conversion on CPU (already numpy)
            spec = torch.from_numpy(spec).unsqueeze(0)  # [1, F, T]
            spec = ta.transforms.AmplitudeToDB(stype="power", top_db=top_db)(spec)
            spec = spec**db_power
            spec = spec[0].numpy()

        return spec

    def _compute_spectrogram_chunk(self, signal, freq_scale):
        """Compute spectrogram for a single chunk of audio, returning numpy array."""
        return self._compute_spectrogram_batch(signal.reshape(1, -1), freq_scale)[0]

    def _cpu_mel(self, tensor):
        """Project the original STFT in blocks without splitting windows."""
        import numpy as np
        from scipy.sparse import csr_matrix

        if self._mel_matrix is None:
            self._mel_matrix = csr_matrix(self.mel_transform.mel_scale.fb.numpy().T)
        linear = self.mel_transform.spectrogram(tensor).numpy()
        matrix = self._mel_matrix
        frames = linear.shape[-1]
        # Keep the contiguous copy of each strided STFT slice near 1 MiB.
        width = max(1, (1024 * 1024) // (linear.itemsize * matrix.shape[1]))
        if len(linear) == 1 and frames <= width:
            return (matrix @ linear[0])[None, ...]
        result = np.empty((len(linear), matrix.shape[0], frames), dtype=linear.dtype)
        for source, target in zip(linear, result):
            for start in range(0, frames, width):
                target[:, start : start + width] = (
                    matrix @ source[:, start : start + width]
                )
        return result

    def _compute_spectrogram_batch(self, signals, freq_scale):
        """Compute spectrograms for equal-length waveforms in one transform."""
        import torch
        import torch.nn.functional as F

        tensor = torch.from_numpy(signals).to(self.device)

        if freq_scale == "log":
            spec = self.linear_transform(tensor)  # [1, n_freqs, n_frames]
            # Retain the single-segment matrix multiply for numerical parity.
            spec = torch.stack(
                [torch.matmul(self.log2_filterbank, item) for item in spec]
            )

        elif freq_scale == "mel":
            if self.use_sparse_mel and tensor.device.type == "cpu":
                return self._cpu_mel(tensor)
            spec = self.mel_transform(tensor)  # [1, n_mels, T]

        elif freq_scale == "linear":
            spec = self.linear_transform(tensor)
            freqs = torch.fft.rfftfreq(
                2 * self.win_length, d=1 / self.cfg.audio.sampling_rate
            )
            mask = (freqs >= self.cfg.audio.min_freq) & (
                freqs <= self.cfg.audio.max_freq
            )
            spec = spec[:, mask, :].unsqueeze(1)  # [1, 1, F_sel, T]

            # downsample frequency to spec_height (energy-preserving)
            spec = F.interpolate(
                spec,
                size=(self.cfg.audio.spec_height, spec.shape[-1]),
                mode="area",
            )
            spec = spec.squeeze(1)  # [1, F, T]

        result = spec.cpu().numpy()
        del spec, tensor
        return result

    def _normalize(self, specs):
        """Normalize values between 0 and 1."""
        for i in range(len(specs)):
            if specs[i] is None:
                continue

            specs[i] -= specs[i].min()
            max = specs[i].max()
            if max > 0:
                specs[i] = specs[i] / max

            # Clip to [0, 1] (like HawkEars)
            specs[i] = specs[i].clip(0, 1)

    def _stereo_signal(self, channels, keep_alternate):
        """Select once after resampling and optionally retain a distinct, usable side."""
        import numpy as np

        left, right = channels
        preferred = self._choose_channel(left, right)
        if not keep_alternate:
            return preferred

        other = right if preferred is left else left
        # Bound the cost of the health checks on long recordings. A constant
        # channel or one saturated for at least 10% of the sample is unusable.
        step = max(1, len(left) // 65536)
        a, b = preferred[::step], other[::step]

        def usable(sample):
            return (
                sample.size > 0
                and np.isfinite(sample).all()
                and np.ptp(sample) > 1e-7
                and np.mean(np.abs(sample) >= 0.999) < 0.1
            )

        if not usable(b):
            return preferred
        if not usable(a):
            return other
        # Skip gain-scaled and polarity-inverted copies of the same recording.
        if abs(np.corrcoef(a, b)[0, 1]) < 0.999999:
            # Share transforms while keeping separate signals and spectrum caches.
            alternate = copy(self)
            alternate.signal = np.asarray(other, dtype=np.float32)
            alternate.cached = alternate.cached_freq_scale = None
            self.alternate = alternate
        return preferred

    def _choose_channel(self, left_signal, right_signal):
        """
        Prefer the non-silent channel with the smaller sum of normalized
        spectrogram values in the opening excerpt, a proxy for background noise.
        """
        import numpy as np

        recording_seconds = int(len(left_signal) / self.cfg.audio.sampling_rate)
        check_seconds = min(recording_seconds, self.cfg.audio.check_seconds)
        if check_seconds == 0:
            # make an arbitrary choice, unless a channel is null
            left_sum = np.sum(left_signal)
            right_sum = np.sum(right_signal)
            if left_sum == 0 and right_sum != 0:
                return right_signal
            elif left_sum != 0 and right_sum == 0:
                return left_signal
            else:
                return left_signal

        self.signal = left_signal
        left_specs, _ = self.get_spectrograms(
            [0], spec_duration=check_seconds, skip_cache=True
        )
        left_spec = left_specs[0]
        self.signal = right_signal
        right_specs, _ = self.get_spectrograms(
            [0], spec_duration=check_seconds, skip_cache=True
        )
        right_spec = right_specs[0]

        left_sum = left_spec.sum()
        right_sum = right_spec.sum()

        if left_sum == 0 and right_sum > 0:
            # left channel is null
            return right_signal
        elif right_sum == 0 and left_sum > 0:
            # right channel is null
            return left_signal

        if left_sum > right_sum:
            # more noise in the left channel
            return right_signal
        else:
            # more noise in the right channel
            return left_signal
