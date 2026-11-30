#!/usr/bin/env python3

# Defer some imports to improve initialization performance.
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import logging
import os
from typing import Optional

from britekit.core import util
from britekit.core.exceptions import DatabaseError
from britekit.training_db.training_db import TrainingDatabase
from britekit.training_db.training_data_provider import TrainingDataProvider


class Reextractor:
    """
    Re-generate spectrograms from audio recordings and update the training database.

    This class extracts spectrograms from audio recordings and imports them into the training database.
    It can process all classes in the database or specific classes specified by name or CSV file.
    If the specified spectrogram group already exists, it will be deleted and recreated.

    In check mode, it only verifies that all required audio files are accessible without
    updating the database.

    Args:
    - cfg_path (str, optional): Path to YAML file defining configuration overrides.
    - db_path (str, optional): Path to the training database. Defaults to cfg.train.training_db.
    - class_name (str, optional): Name of a specific class to reextract. If omitted, processes all classes.
    - classes_path (str, optional): Path to CSV file listing classes to reextract. Alternative to class_name.
    - check (bool): If True, only check that all recording paths are accessible without updating database.
    - spec_group (str): Spectrogram group name for storing the extracted spectrograms. Defaults to 'default'.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        class_name: Optional[str] = None,
        classes_path: Optional[str] = None,
        offset: float = 0.0,
        check: bool = False,
        spec_group: str = "default",
    ):

        self.db_path = db_path
        self.class_name = class_name
        self.classes_path = classes_path
        self.offset = offset
        self.check = check
        self.spec_group = spec_group

    # Resample audio data
    def _resample(self, waveform, original_sampling_rate, desired_sampling_rate):
        import torch
        import torchaudio.transforms as T

        waveform = torch.from_numpy(waveform)
        resampler = T.Resample(
            original_sampling_rate, desired_sampling_rate, dtype=waveform.dtype
        )
        return resampler(waveform).numpy()

    # Perform the re-extract
    def run(self, quiet=False):
        import pandas as pd
        from britekit.core.config_loader import get_config

        cfg = get_config()  # Validate writer precision before replacing a spec group.

        with TrainingDatabase(self.db_path) as db:
            if self.class_name is None and self.classes_path is None:
                recordings = db.get_recording()
            elif self.classes_path:
                df = pd.read_csv(self.classes_path)
                if "Name" not in df:
                    logging.error(
                        f'Error: column "Name" not found in {self.classes_path}.'
                    )
                    quit()

                class_names = df["Name"].to_list()
                recordings = []
                seen_recording_ids = set()
                for name in class_names:
                    for recording in db.get_recording_by_class(name):
                        # A recording can belong to several selected classes.
                        # Its segments must be extracted only once per group.
                        if recording.id not in seen_recording_ids:
                            recordings.append(recording)
                            seen_recording_ids.add(recording.id)
            else:
                assert self.class_name is not None
                recordings = db.get_recording_by_class(self.class_name)

            if len(recordings) == 0:
                logging.error("No matching recordings found.")
                quit()

            if not quiet:
                logging.info(f"Found {len(recordings)} matching recordings.")

            # Check if we have audio for all recordings.
            # We call get_segments more than once if check is not specified.
            # If we kept them all we might run out of memory.
            have_all_audio = True
            for recording in recordings:
                if recording.path:
                    if not os.path.exists(recording.path):
                        logging.error(f"Error: path {recording.path} not found.")
                        have_all_audio = False
                else:
                    segments = db.get_segment(
                        {"RecordingID": recording.id}, include_audio=True
                    )
                    for segment in segments:
                        if segment.audio is None:
                            logging.error(
                                f"Error: no audio found for recording with ID={recording.id} and filename = {recording.filename}."
                            )
                            have_all_audio = False
                            break

            if have_all_audio and not quiet:
                logging.info("Found all required recordings.")

            if self.check or not have_all_audio:
                return

            # Delete existing spec_values of the same group and class
            specgroup_results = db.get_specgroup({"Name": self.spec_group})
            if len(specgroup_results) > 0:
                if self.class_name is None:
                    # Deleting the spec_group efficiently deletes all corresponding spec_values
                    db.delete_specgroup({"Name": self.spec_group})
                else:
                    db.delete_specvalues_by_recording(
                        specgroup_results[0].id, (r.id for r in recordings)
                    )

            # Get the ID of the spec_group, inserting a new record if we just deleted it
            specgroup_id = TrainingDataProvider(db).specgroup_id(self.spec_group)

            self._extract(db, recordings, specgroup_id, cfg.audio.spec_bits, quiet)

    def _extract(self, db, recordings, specgroup_id, bits, quiet):
        from tqdm.auto import tqdm

        from britekit.core.audio import Audio

        def load(audio, recording):
            if recording.path:
                audio.load(recording.path)
            else:
                logging.warning(
                    f"No recording path specified for recording {recording.id}"
                )

        def compress(batch, segments, offsets):
            return [
                (segments[i].id, offsets[i], util.compress_spectrogram(spec, bits=bits))
                for i, spec in batch
            ]

        pending_writes = 0
        # A single caller owns SQLite. Keep one recording ahead on the loader
        # and one batch ahead on the compressor while computing spectrograms.
        with (
            tqdm(
                total=len(recordings),
                desc="Re-extracting",
                unit="recording",
                disable=quiet,
                dynamic_ncols=True,
                # Estimate remaining time from the whole run so individual
                # recordings with different durations do not dominate the ETA.
                smoothing=0,
            ) as progress,
            ThreadPoolExecutor(max_workers=1) as loader,
            ThreadPoolExecutor(max_workers=1) as compressor,
        ):
            audio = Audio()
            # Share the configured transforms, with separate waveforms and caches.
            spare = copy(audio)
            loaded = loader.submit(load, audio, recordings[0])
            pending = None

            def write(rows, processed_offsets):
                nonlocal pending_writes
                for segment_id, offset, value in rows:
                    db.insert_specvalue(value, specgroup_id, segment_id, commit=False)
                    if self.offset != 0 and offset not in processed_offsets:
                        try:
                            db.update_segment(
                                segment_id, "Offset", offset, commit=False
                            )
                        except DatabaseError:
                            # The updated offset may already belong to another segment.
                            pass
                        else:
                            processed_offsets.add(offset)
                    pending_writes += 1
                    if pending_writes == 256:
                        db.conn.commit()
                        pending_writes = 0

            for index, recording in enumerate(recordings):
                loaded.result()
                if index + 1 < len(recordings):
                    loaded = loader.submit(load, spare, recordings[index + 1])
                if recording.path:
                    segments = db.get_segment({"RecordingID": recording.id})
                    offsets = [
                        max(0, segment.offset + self.offset) for segment in segments
                    ]
                    processed_offsets: set[float] = set()
                    for batch in audio.iter_spectrogram_batches(offsets):
                        previous = pending
                        pending = (
                            compressor.submit(compress, batch, segments, offsets),
                            processed_offsets,
                        )
                        if previous is not None:
                            write(previous[0].result(), previous[1])
                audio, spare = spare, audio
                if index + 1 < len(recordings):
                    progress.update(1)
            if pending is not None:
                write(pending[0].result(), pending[1])
            db.conn.commit()
            progress.update(1)
