#!/usr/bin/env python3

# Defer some imports to improve initialization performance.
from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from britekit.core.config_loader import get_config
from britekit.core.exceptions import InferenceError
from britekit.core.predictor import Predictor
from britekit.core import util


def _audacity_time(seconds: float) -> str:
    """Keep the familiar two decimals when they preserve the exact boundary."""
    short = f"{seconds:.2f}"
    return short if float(short) == seconds else str(seconds)


class Analyzer:
    """
    Basic inference logic using Predictor class, with multi-threading and multi-recording support.
    """

    def __init__(self, audio_overrides: Optional[Mapping[str, Any]] = None):
        self.cfg = get_config()
        self.audio_overrides = dict(audio_overrides or {})
        self.dataframes: list[Any] = []

        exclude_list = self.cfg.misc.exclude_list
        self.exclude_set = set()  # Initialize empty set by default
        if exclude_list:
            if not os.path.exists(exclude_list):
                raise InferenceError(f'Ignore file "{exclude_list}" not found.')

            self.exclude_set = set(util.get_file_lines(exclude_list))

    @staticmethod
    def _split_list(input_list, n):
        """
        Split the input list into `n` lists based on index modulo `n`.

        Args:
        - input_list (list): The input list to split.
        - n (int): Number of resulting groups.

        Returns:
            List[List]: A list of `n` lists, where each sublist contains elements
                        whose indices mod n are equal.
        """
        result = [[] for _ in range(n)]
        for i, item in enumerate(input_list):
            result[i % n].append(item)
        return result

    def _process_recordings(
        self,
        recording_paths,
        output_path,
        rtype,
        start_seconds,
        thread_num,
        show=False,
        advance=None,
    ):
        """
        This runs on its own thread and processes all recordings in the given list.

        Args:
        - recording_paths (list): Individual recording paths.
        - output_path (str): Where to write the output.
        - rtype (str): Output format: "audacity", "csv" or "both".
        - start_seconds (float): Where to start processing each recording, in seconds from start.
        - thread_num (int): Thread number:
        - show (bool): If true, show the top scores for the first spectrogram, then stop.
        """
        predictor = Predictor(
            self.cfg.misc.ckpt_folder,
            cfg=self.cfg,
            audio_overrides=self.audio_overrides,
        )
        for recording_path in recording_paths:
            if advance is None:
                logging.info(f"[Thread {thread_num}] Processing {recording_path}")

            if self.cfg.infer.initial_offsets is None:
                scores, frame_map, offsets = predictor.get_recording_scores(
                    recording_path, start_seconds
                )
            else:
                frame_map = predictor.get_overlapping_scores(
                    recording_path, self.cfg.infer.initial_offsets
                )
                scores, offsets = None, None

            if show:
                predictor.show_scores(scores, frame_map)  # log the scores for debugging

            recording_name = Path(recording_path).stem
            if rtype in {"audacity", "both"}:
                file_path = str(Path(output_path) / f"{recording_name}_scores.txt")
                self._save_audacity_labels(
                    predictor, scores, frame_map, offsets, file_path
                )

            if rtype in {"csv", "both"}:
                dataframe = predictor.get_dataframe(
                    scores,
                    frame_map,
                    offsets,
                    recording_name,
                    recording_duration=predictor.audio.source_duration,
                )
                self.dataframes.append(dataframe)

            if advance is not None:
                advance()
            if show:
                break

        if thread_num == 1:
            predictor.save_manifest(output_path)

    def _save_audacity_labels(
        self,
        predictor: Predictor,
        scores,
        frame_map,
        start_times: list[float],
        file_path: str,
    ) -> None:
        """
        Given an array of raw scores, convert to Audacity labels and save in the given file.

        Args:
        - scores (np.ndarray): Segment-level scores of shape (num_spectrograms, num_species).
        - frame_map (np.ndarray, optional): Frame-level scores of shape (num_frames, num_species).
            If provided, uses frame-level labels; otherwise uses segment-level labels.
        - start_times (list[float]): Start time in seconds for each spectrogram.
        - file_path (str): Output path for the Audacity label file.

        Returns:
            None: Writes the labels directly to the specified file.
        """

        if frame_map is None:
            labels = predictor.get_segment_labels(
                scores, start_times, recording_duration=predictor.audio.source_duration
            )
        else:
            labels = predictor.get_frame_labels(
                frame_map, recording_duration=predictor.audio.source_duration
            )

        try:
            with open(file_path, "w") as out_file:
                for name in sorted(labels):
                    class_name = predictor.get_class_name(name)
                    if class_name in self.exclude_set:
                        continue

                    for label in labels[name]:
                        start = _audacity_time(label.start_time)
                        end = _audacity_time(label.end_time)
                        out_file.write(f"{start}\t{end}\t{name};{label.score:.3f}\n")
        except (IOError, OSError) as e:
            raise InferenceError(
                f"Failed to write Audacity labels to {file_path}: {str(e)}"
            )

    def run(
        self,
        input_path: str,
        output_path: str,
        rtype: str = "audacity",
        start_seconds: float = 0,
        show: bool = False,
        show_progress: bool = False,
    ):
        """
        Run inference.

        Args:
        - input_path (str): Recording or directory containing recordings.
        - output_path (str): Output directory.
        - rtype (str): Output format: "audacity", "csv" or "both".
        - start_seconds (float): Where to start processing each recording, in seconds.
        - show (bool): If true, show scores for the first spectrogram, then stop.
        For example, '71' and '1:11' have the same meaning, and cause the first 71 seconds to be ignored. Default = 0.
        """
        import pandas as pd
        from britekit.core.recording_progress import recording_progress

        if os.path.isfile(input_path):
            recording_paths = [input_path]
        else:
            recording_paths = util.get_audio_files(input_path)
            if len(recording_paths) == 0:
                raise InferenceError(f'No audio recordings found in "{input_path}"')

        if not os.path.exists(output_path):
            os.makedirs(output_path)

        self.dataframes = []
        num_threads = min(self.cfg.infer.num_threads, len(recording_paths))
        with recording_progress(
            "Analyzing", len(recording_paths), show_progress
        ) as advance:
            if num_threads == 1:
                self._process_recordings(
                    recording_paths,
                    output_path,
                    rtype,
                    start_seconds,
                    1,
                    show,
                    advance,
                )
            else:
                recordings_per_thread = self._split_list(recording_paths, num_threads)
                with ThreadPoolExecutor(max_workers=num_threads) as pool:
                    futures = [
                        pool.submit(
                            self._process_recordings,
                            paths,
                            output_path,
                            rtype,
                            start_seconds,
                            thread_num,
                            show,
                            advance,
                        )
                        for thread_num, paths in enumerate(recordings_per_thread, 1)
                    ]
                    # Surface worker failures before publishing a combined CSV.
                    for future in futures:
                        future.result()

        if rtype in {"csv", "both"}:
            file_path = os.path.join(output_path, "scores.csv")
            non_empty_dfs = [df for df in self.dataframes if not df.empty]
            if non_empty_dfs:
                df = pd.concat(non_empty_dfs, ignore_index=True)
            else:
                df = pd.DataFrame(
                    columns=["recording", "name", "start_time", "end_time", "score"]
                )

            if not df.empty:
                # remove the excluded classes
                for name in self.exclude_set:
                    df = df[df["name"] != name]

                # sort and save
                df = df.sort_values(by=["recording", "name", "start_time"])

            # Preserve sub-millisecond recording boundaries in the time columns.
            df["score"] = df["score"].map(lambda value: f"{value:.3f}")
            df.to_csv(file_path, index=False)
