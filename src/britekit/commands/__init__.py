#!/usr/bin/env python3

from ._analyze import analyze
from ._analyze_db import analyze_db
from ._audioset import audioset
from ._calibrate import calibrate
from ._compile_location_catalog import compile_location_catalog
from ._ckpt_ops import ckpt_avg, ckpt_coreml, ckpt_freeze, ckpt_onnx
from ._db_add import add_cat, add_class, add_src, add_stype
from ._db_delete import (
    del_cat,
    del_class,
    del_rec,
    del_sgroup,
    del_seg,
    del_src,
    del_stype,
)
from ._dedup import dedup_rec, dedup_seg
from ._embed import embed
from ._ensemble import ensemble
from ._db_copy import copy_class
from ._extract import extract_all, extract_by_csv, extract_by_image

from ._inat import inat
from ._init import init
from ._migrate_occurrence import migrate_occurrence
from ._pickle import export_training, pickle_frame, pickle_occurrence, pickle_train
from ._pickle_frame_infer import pickle_frame_infer
from ._plot import plot_by_csv, plot_db, plot_dir, plot_occlude, plot_rec, plot_test
from ._plot_frame import plot_frame
from ._reextract import reextract
from ._reports import rpt_ann, rpt_db, rpt_epochs, rpt_iou, rpt_labels, rpt_test
from ._search import search
from ._prototype_export import prototype_export
from ._teacher_targets import teacher_targets
from ._train import train, find_lr
from ._tune import tune
from ._wav2mp3 import wav2mp3
from ._xeno import xeno
from ._youtube import youtube

__all__ = [
    "add_cat",
    "add_class",
    "add_src",
    "add_stype",
    "analyze",
    "analyze_db",
    "audioset",
    "calibrate",
    "compile_location_catalog",
    "ckpt_avg",
    "ckpt_freeze",
    "ckpt_coreml",
    "ckpt_onnx",
    "copy_class",
    "copy_samples",
    "dedup_rec",
    "dedup_seg",
    "del_cat",
    "del_class",
    "del_rec",
    "del_seg",
    "del_sgroup",
    "del_src",
    "del_stype",
    "embed",
    "ensemble",
    "export_training",
    "extract_all",
    "extract_by_csv",
    "extract_by_image",
    "find_lr",
    "inat",
    "init",
    "migrate_occurrence",
    "pickle_frame",
    "pickle_frame_infer",
    "pickle_occurrence",
    "pickle_train",
    "plot_by_csv",
    "plot_db",
    "plot_dir",
    "plot_occlude",
    "plot_frame",
    "plot_rec",
    "plot_test",
    "reextract",
    "rpt_ann",
    "rpt_cal",
    "rpt_db",
    "rpt_epochs",
    "rpt_iou",
    "rpt_labels",
    "rpt_test",
    "search",
    "teacher_targets",
    "prototype_export",
    "train",
    "tune",
    "wav2mp3",
    "xeno",
    "youtube",
]
