#!/usr/bin/env python3

# File name starts with _ to keep it out of typeahead for API users.
# Defer some imports to improve --help performance.
import os
from pathlib import Path
import time
from typing import Any, cast, Optional

import click

from britekit.core.config_loader import get_config
from britekit.core.exceptions import InferenceError
from britekit.core.util import cli_help_from_doc


def analyze(
    cfg_path: Optional[str] = None,
    input_path: str = "",
    output_path: str = "",
    rtype: str = "audacity",
    start_seconds: float = 0,
    min_score: Optional[float] = None,
    num_threads: Optional[int] = None,
    overlap: Optional[float] = None,
    segment_len: Optional[float] = None,
    top: bool = False,
    ckpt_path: Optional[str] = None,
    show_progress: bool = False,
):
    """
    Run inference on audio recordings to detect and classify sounds.

    This command processes audio files or directories and generates predictions
    using a trained model or ensemble. The output can be saved as Audacity labels,
    CSV files, or both.

    Args:
    - cfg_path (str): Optional path to YAML file defining config overrides.
    - input_path (str): Required path to input audio file or directory containing audio files.
    - output_path (str): Optional path to output directory. Defaults to input directory.
    - rtype (str): Output format type. Options are "audacity", "csv", or "both". Defaults to "audacity".
    - start_seconds (float): Where to start processing each recording, in seconds.
      For example, '71' and '1:11' have the same meaning, and cause the first 71 seconds to be ignored. Default = 0.
    - min_score (float, optional): Confidence threshold. Predictions below this value are excluded.
    - num_threads (int, optional): Number of threads to use for processing. Defaults to value from config.
    - overlap (float, optional): Spectrogram overlap in seconds for sliding window analysis.
    - segment_len (float, optional): Fixed segment length in seconds. For frame scores, each
        class uses 75% of its highest score and 25% of its second highest in the window.
        A lone frame keeps its score. Omit this option for variable-length labels.
    - show_progress (bool): Display progress on an interactive terminal.
    - top (bool): If true, show the top scores for the first spectrogram, then stop.
    - ckpt_path (str, optional): Path to checkpoint file or directory, overriding ckpt_folder in config.
    """

    # defer slow imports to improve --help performance
    import logging
    from britekit.core import util
    from britekit.core.analyzer import Analyzer

    cfg = get_config(cfg_path)
    audio_overrides = {}
    if cfg_path is not None:
        from omegaconf import OmegaConf

        raw_cfg = OmegaConf.load(cfg_path)
        if "audio" in raw_cfg:
            audio_overrides = cast(
                dict[str, Any], OmegaConf.to_container(raw_cfg.audio, resolve=True)
            )
    try:
        if rtype not in {"audacity", "csv", "both"}:
            logging.error(f"Error. invalid rtype value: {rtype}")
            quit()

        if output_path:
            if not os.path.exists(output_path):
                os.makedirs(output_path)
        else:
            if os.path.isdir(input_path):
                output_path = input_path
            else:
                output_path = str(Path(input_path).parent)

        if min_score is not None:
            cfg.infer.min_score = min_score

        if num_threads is not None:
            cfg.infer.num_threads = num_threads

        if overlap is not None:
            cfg.infer.overlap = overlap

        if segment_len is not None:
            cfg.infer.segment_len = segment_len

        if ckpt_path is not None:
            cfg.misc.ckpt_folder = ckpt_path

        backend = "Core ML" if cfg.infer.coreml else util.get_device().upper()
        logging.info("Using %s for inference", backend)

        start_time = time.time()
        analyzer = Analyzer(audio_overrides=audio_overrides)
        analyzer.run(
            input_path,
            output_path,
            rtype,
            start_seconds,
            top,
            show_progress=show_progress,
        )
        elapsed_time = util.format_elapsed_time(start_time, time.time())
        logging.info(f"Elapsed time = {elapsed_time}")
    except InferenceError as e:
        logging.error(e)


@click.command(
    name="analyze",
    short_help="Run inference on audio recordings.",
    help=cli_help_from_doc(analyze.__doc__),
)
@click.argument(
    "input_arg",
    required=False,
    default=None,
    type=click.Path(exists=True, file_okay=True, dir_okay=True),
    metavar="[INPUT_PATH]",
)
@click.option(
    "-c",
    "--cfg",
    "cfg_path",
    type=click.Path(exists=True),
    required=False,
    help="Path to YAML file defining config overrides.",
)
@click.option(
    "-i",
    "--input",
    "input_path",
    type=click.Path(exists=True, file_okay=True, dir_okay=True),
    help="Path to input directory or recording (alternative to positional INPUT_PATH).",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(file_okay=False, dir_okay=True),
    help="Path to output directory (optional, defaults to input directory).",
)
@click.option(
    "-r",
    "--rtype",
    type=str,
    default="audacity",
    help='Output format type. Options are "audacity", "csv", or "both". Default="audacity".',
)
@click.option(
    "--start",
    "start_seconds_str",
    type=str,
    help="Where to start processing each recording, in seconds. For example, '71' and '1:11' have the same meaning, and cause the first 71 seconds to be ignored. Default = 0.",
)
@click.option(
    "-m",
    "--min_score",
    "min_score",
    type=float,
    help="Threshold, so predictions lower than this value are excluded.",
)
@click.option(
    "--threads",
    "num_threads",
    type=int,
    help="Number of threads (optional, default = 3)",
)
@click.option(
    "--overlap",
    "overlap",
    type=float,
    help="Amount of segment overlap in seconds.",
)
@click.option(
    "--seg",
    "segment_len",
    type=float,
    help="Optional segment length in seconds. If specified, labels are fixed-length. Otherwise they are variable-length.",
)
@click.option(
    "--top",
    "top",
    is_flag=True,
    help="If specified, show the top scores for the first spectrogram, then stop.",
)
@click.option(
    "--ckpt",
    "ckpt_path",
    type=click.Path(exists=True, file_okay=True, dir_okay=True),
    help="Path to checkpoint file or directory, overriding ckpt_folder in config.",
)
@click.option(
    "--debug",
    "debug",
    is_flag=True,
    help="If specified, turn on debug logging.",
)
def _analyze_cmd(
    input_arg: Optional[str],
    cfg_path: str,
    input_path: str,
    output_path: str,
    rtype: str,
    start_seconds_str: Optional[str],
    min_score: Optional[float],
    num_threads: Optional[int],
    overlap: Optional[float],
    segment_len: Optional[float],
    top: bool,
    ckpt_path: Optional[str],
    debug: bool,
):
    import logging
    from britekit.core import util

    if input_arg is not None and input_path is not None:
        raise click.UsageError(
            "INPUT_PATH cannot be specified as both a positional argument and --input."
        )
    input_path = input_arg or input_path

    if debug:
        util.set_logging(level=logging.DEBUG, timestamp=True)
    else:
        util.set_logging(level=logging.INFO, timestamp=True)

    if start_seconds_str:
        start_seconds = util.get_seconds_from_time_string(start_seconds_str)
    else:
        start_seconds = 0

    analyze(
        cfg_path,
        input_path,
        output_path,
        rtype,
        start_seconds,
        min_score,
        num_threads,
        overlap,
        segment_len,
        top,
        ckpt_path,
        show_progress=not debug and not top,
    )
