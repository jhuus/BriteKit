#!/usr/bin/env python3

import logging
import warnings

import click

try:
    from .__about__ import __version__  # type: ignore
except Exception:
    try:
        from importlib.metadata import version as _pkg_version  # type: ignore

        __version__ = _pkg_version("britekit")  # type: ignore[assignment]
    except Exception:
        __version__ = "0.0.0"  # last-resort fallback

from .commands._analyze import _analyze_cmd
from .commands._analyze_db import _analyze_db_cmd
from .commands._audioset import _audioset_cmd
from .commands._calibrate import _calibrate_cmd
from .commands._compile_location_catalog import _compile_location_catalog_cmd
from .commands._ckpt_ops import (
    _ckpt_coreml_cmd,
    _ckpt_avg_cmd,
    _ckpt_freeze_cmd,
    _ckpt_onnx_cmd,
)
from .commands._db_add import (
    _add_cat_cmd,
    _add_class_cmd,
    _add_src_cmd,
    _add_stype_cmd,
)
from .commands._db_delete import (
    _del_cat_cmd,
    _del_class_cmd,
    _del_rec_cmd,
    _del_seg_cmd,
    _del_sgroup_cmd,
    _del_src_cmd,
    _del_stype_cmd,
)
from .commands._db_copy import _copy_class_cmd
from .commands._dedup import _dedup_rec_cmd, _dedup_seg_cmd
from .commands._embed import _embed_cmd
from .commands._ensemble import _ensemble_cmd
from .commands._extract import (
    _extract_all_cmd,
    _extract_by_csv_cmd,
    _extract_by_image_cmd,
)
from .commands._inat import _inat_cmd
from .commands._init import _init_cmd
from .commands._migrate_occurrence import _migrate_occurrence_cmd
from .commands._pickle import (
    _pickle_frame_cmd,
    _pickle_occurrence_cmd,
    _pickle_train_cmd,
    _export_training_cmd,
)
from .commands._pickle_frame_infer import _pickle_frame_infer_cmd
from .commands._plot_frame import _plot_frame_cmd
from .commands._plot import (
    _plot_by_csv_cmd,
    _plot_db_cmd,
    _plot_dir_cmd,
    _plot_occlude_cmd,
    _plot_rec_cmd,
    _plot_test_cmd,
)
from .commands._reextract import _reextract_cmd
from .commands._reports import (
    _rpt_ann_cmd,
    _rpt_db_cmd,
    _rpt_epochs_cmd,
    _rpt_iou_cmd,
    _rpt_labels_cmd,
    _rpt_test_cmd,
)
from .commands._search import _search_cmd
from .commands._prototype_export import _prototype_export_cmd
from .commands._teacher_targets import _teacher_targets_cmd
from .commands._train import _find_lr_cmd, _train_cmd
from .commands._tune import _tune_cmd
from .commands._wav2mp3 import _wav2mp3_cmd
from .commands._xeno import _xeno_cmd
from .commands._youtube import _youtube_cmd

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
logging.getLogger("pyinaturalist").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

warnings.filterwarnings("ignore", message="Found keys that are in the model state dict")


@click.group()
@click.version_option(__version__)  # enabled the "britekit --version" command
def cli():
    """BriteKit CLI tools."""
    from britekit.core.torch_compat import check_torch_versions

    try:
        check_torch_versions()
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


cli.add_command(_add_cat_cmd)
cli.add_command(_add_stype_cmd)
cli.add_command(_add_src_cmd)
cli.add_command(_add_class_cmd)
cli.add_command(_analyze_cmd)
cli.add_command(_analyze_db_cmd)
cli.add_command(_audioset_cmd)

cli.add_command(_calibrate_cmd)
cli.add_command(_compile_location_catalog_cmd)
cli.add_command(_ckpt_avg_cmd)
cli.add_command(_ckpt_freeze_cmd)
cli.add_command(_ckpt_coreml_cmd)
cli.add_command(_ckpt_onnx_cmd)

cli.add_command(_copy_class_cmd)
cli.add_command(_dedup_rec_cmd)
cli.add_command(_dedup_seg_cmd)
cli.add_command(_del_cat_cmd)
cli.add_command(_del_class_cmd)
cli.add_command(_del_rec_cmd)
cli.add_command(_del_seg_cmd)
cli.add_command(_del_sgroup_cmd)
cli.add_command(_del_src_cmd)
cli.add_command(_del_stype_cmd)

cli.add_command(_embed_cmd)
cli.add_command(_ensemble_cmd)
cli.add_command(_extract_all_cmd)
cli.add_command(_extract_by_csv_cmd)
cli.add_command(_extract_by_image_cmd)

cli.add_command(_find_lr_cmd)

cli.add_command(_inat_cmd)
cli.add_command(_init_cmd)
cli.add_command(_migrate_occurrence_cmd)

cli.add_command(_pickle_frame_cmd)
cli.add_command(_pickle_frame_infer_cmd)
cli.add_command(_pickle_occurrence_cmd)
cli.add_command(_pickle_train_cmd)
cli.add_command(_export_training_cmd)
cli.add_command(_plot_by_csv_cmd)
cli.add_command(_plot_dir_cmd)
cli.add_command(_plot_db_cmd)
cli.add_command(_plot_occlude_cmd)
cli.add_command(_plot_frame_cmd)
cli.add_command(_plot_rec_cmd)
cli.add_command(_plot_test_cmd)

cli.add_command(_search_cmd)
cli.add_command(_teacher_targets_cmd)

cli.add_command(_reextract_cmd)
cli.add_command(_rpt_ann_cmd)
cli.add_command(_rpt_db_cmd)
cli.add_command(_rpt_epochs_cmd)
cli.add_command(_rpt_iou_cmd)
cli.add_command(_rpt_labels_cmd)
cli.add_command(_rpt_test_cmd)

cli.add_command(_train_cmd)
cli.add_command(_tune_cmd)

cli.add_command(_wav2mp3_cmd)

cli.add_command(_xeno_cmd)

cli.add_command(_youtube_cmd)

cli.add_command(_prototype_export_cmd)
