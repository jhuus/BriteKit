#!/usr/bin/env python3

# File name starts with _ to keep it out of typeahead for API users.
# Defer some imports to improve --help performance.
import glob
import logging
import os
from typing import Optional

import click

from britekit.core.config_loader import get_config
from britekit.core import util


def ckpt_avg(input_path: str = "", output_path: Optional[str] = None):
    """
    Average the weights of multiple model checkpoints to create an ensemble checkpoint.

    This command loads multiple checkpoint files from a directory and creates a new checkpoint
    with averaged weights.

    Args:
    - input_path (str): Required directory containing checkpoint files (*.ckpt) to average.
    - output_path (str, optional): Path for the output averaged checkpoint.
        Defaults to "average.ckpt" in the input directory.
    """
    import torch

    ckpt_paths = glob.glob(os.path.join(input_path, "*.ckpt"))
    if not output_path:
        output_path = os.path.join(input_path, "average.ckpt")

    checkpoints = [torch.load(str(path), map_location="cpu") for path in ckpt_paths]
    averaged_ckpt = checkpoints[0].copy()

    avg_state_dict = {}
    for key in checkpoints[0]["state_dict"]:
        tensors = [ckpt["state_dict"][key] for ckpt in checkpoints]

        if torch.is_floating_point(tensors[0]) or tensors[0].is_complex():
            # Safe to average directly
            stacked = torch.stack(tensors, dim=0)
            avg_state_dict[key] = stacked.mean(dim=0)
        else:
            # Integer tensors – use majority vote or just take the first (common for counters)
            avg_state_dict[key] = tensors[0]  # or use mode if preferred

    averaged_ckpt["state_dict"] = avg_state_dict
    torch.save(averaged_ckpt, str(output_path))
    logging.info(f"Saved checkpoint with average weights in {output_path}")


@click.command(
    name="ckpt-avg",
    short_help="Average the weights of several checkpoints.",
    help=util.cli_help_from_doc(ckpt_avg.__doc__),
)
@click.option(
    "-i",
    "--input",
    "input_path",
    required=True,
    type=click.Path(file_okay=False, dir_okay=True),
    help="Directory containing checkpoints to average",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    required=False,
    type=click.Path(file_okay=True, dir_okay=False),
    help="Optional path to output checkpoint. Default is average.ckpt in the input directory",
)
def _ckpt_avg_cmd(input_path: str, output_path: str):
    util.set_logging()
    ckpt_avg(input_path, output_path)


def ckpt_freeze(input_path: str = ""):
    """
    Freeze the backbone weights of a checkpoint to reduce file size and improve inference speed.

    This command loads a PyTorch checkpoint and freezes the backbone weights, which removes
    training-specific information like gradients and optimizer states. This significantly
    reduces the checkpoint file size and can improve inference performance.

    The original checkpoint is preserved with a ".original" extension, and the frozen
    version replaces the original file. Frozen checkpoints are optimized for deployment
    and inference rather than continued training.

    Args:
    - input_path (str): Required path to a checkpoint file, or a directory of checkpoint files, to freeze.
    """
    import lightning.pytorch as pl
    from britekit.models.model_loader import load_from_checkpoint

    if os.path.isdir(input_path):
        ckpt_paths = glob.glob(os.path.join(input_path, "*.ckpt"))
    else:
        ckpt_paths = [input_path]

    for ckpt_path in ckpt_paths:
        logging.info(f"Freezing {ckpt_path}")
        renamed_path = ckpt_path + ".original"
        os.rename(ckpt_path, renamed_path)
        model = load_from_checkpoint(renamed_path)
        model.freeze()

        trainer = pl.Trainer()
        trainer.strategy.connect(model)
        trainer.save_checkpoint(ckpt_path)


@click.command(
    name="ckpt-freeze",
    short_help="Freeze the backbone weights of a checkpoint.",
    help=util.cli_help_from_doc(ckpt_freeze.__doc__),
)
@click.option(
    "-i",
    "--input",
    "input_path",
    required=True,
    type=click.Path(file_okay=True, dir_okay=True),
    help="Path to checkpoint file or directory of checkpoints to freeze",
)
def _ckpt_freeze_cmd(input_path: str):
    util.set_logging()
    ckpt_freeze(input_path)


def ckpt_onnx(
    cfg_path: Optional[str] = None,
    input_path: str = "",
):
    """
    Convert a PyTorch checkpoint to ONNX format for deployment with OpenVINO.

    This command converts a trained PyTorch model checkpoint to ONNX (Open Neural Network
    Exchange) format, which enables deployment using Intel's OpenVINO toolkit. ONNX format
    allows for optimized inference on CPU.

    The conversion process creates a new ONNX file with the same base name as the input
    checkpoint.

    Args:
    - cfg_path (str, optional): Path to YAML file defining config overrides.
    - input_path (str): Required path to a checkpoint file, or a directory of checkpoint files, to convert.
    """
    import torch
    from britekit.models.model_loader import load_from_checkpoint
    from britekit.models.export_util import fold_scaled_std_convs

    cfg = get_config(cfg_path)

    if os.path.isdir(input_path):
        ckpt_paths = glob.glob(os.path.join(input_path, "*.ckpt"))
    else:
        ckpt_paths = [input_path]

    for ckpt_path in ckpt_paths:
        logging.info(f"Converting {ckpt_path}")
        base, _ = os.path.splitext(ckpt_path)
        output_path = base + ".onnx"
        model = load_from_checkpoint(ckpt_path)
        model.eval()
        fold_scaled_std_convs(model)
        input_sample = torch.randn(
            (
                cfg.infer.openvino_block_size,
                1,
                cfg.audio.spec_height,
                cfg.audio.spec_width,
            )
        )
        model.to_onnx(output_path, input_sample, export_params=True)


@click.command(
    name="ckpt-onnx",
    short_help="Convert a checkpoint to onnx format for use with openvino.",
    help=util.cli_help_from_doc(ckpt_onnx.__doc__),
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
    required=True,
    type=click.Path(file_okay=True, dir_okay=True),
    help="Path to checkpoint file or directory of checkpoints to convert to ONNX format",
)
def _ckpt_onnx_cmd(
    cfg_path: str,
    input_path: str,
):
    util.set_logging()
    ckpt_onnx(cfg_path, input_path)


def ckpt_coreml(
    input_path: str,
    cfg_path: Optional[str] = None,
    batch_size: Optional[int] = None,
    precision: str = "fp16",
    duration: Optional[float] = None,
):
    """Export a checkpoint or directory of checkpoints as Core ML packages.

    Writes companion .mlpackage directories alongside the original checkpoints.
    The batch limit defaults to infer.coreml_block_size. Duration defaults to
    the checkpoint setting and must match the inference window.

    Args:
    - input_path (str): Checkpoint file or directory.
    - cfg_path (str, optional): YAML configuration file.
    - batch_size (int, optional): Maximum clips per Core ML call.
    - precision (str): Internal compute precision, fp16 or fp32.
    - duration (float, optional): Override the inference window in seconds.
    """
    from copy import deepcopy
    from pathlib import Path
    from britekit.core.exceptions import InputError
    from britekit.models.coreml import export_package

    cfg = get_config(cfg_path)
    if cfg_path and duration is None:
        from omegaconf import OmegaConf

        if (
            OmegaConf.select(OmegaConf.load(cfg_path), "audio.spec_duration")
            is not None
        ):
            duration = cfg.audio.spec_duration
    if batch_size is None:
        batch_size = cfg.infer.coreml_block_size
    if batch_size < 1 or precision not in ("fp16", "fp32"):
        raise InputError("Expected a positive batch size and fp16 or fp32 precision")
    if duration is not None and duration <= 0:
        raise InputError("Duration must be positive")
    source = Path(input_path)
    paths = sorted(source.glob("*.ckpt")) if source.is_dir() else [source]
    if not paths or any(not p.is_file() or p.suffix != ".ckpt" for p in paths):
        raise InputError(f"No valid checkpoints found at {source}")
    for path in paths:
        logging.info("Exporting %s to Core ML", path)
        export_package(path, deepcopy(cfg), batch_size, precision, duration)


@click.command(name="ckpt-coreml", help=util.cli_help_from_doc(ckpt_coreml.__doc__))
@click.option(
    "-i",
    "--input",
    "input_path",
    required=True,
    type=click.Path(exists=True),
    help="Checkpoint file or directory.",
)
@click.option(
    "-c",
    "--cfg",
    "cfg_path",
    type=click.Path(exists=True, dir_okay=False),
    help="YAML configuration.",
)
@click.option(
    "--batch-size", type=click.IntRange(min=1), help="Maximum clips per batch."
)
@click.option(
    "--precision",
    type=click.Choice(["fp16", "fp32"]),
    default="fp16",
    show_default=True,
)
@click.option(
    "--duration",
    type=click.FloatRange(min=0, min_open=True),
    help="Inference window in seconds.",
)
def _ckpt_coreml_cmd(**kwargs):
    util.set_logging()
    ckpt_coreml(**kwargs)
