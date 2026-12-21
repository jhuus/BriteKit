#!/usr/bin/env python3

# Defer some imports to improve initialization performance.
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional, cast
import yaml

from britekit.core.config_loader import get_config
from britekit.models.model_inspector import ModelInspector, probe_backbone
from britekit.core.util import cfg_to_pure, get_device

if TYPE_CHECKING:
    from lightning.pytorch.trainer.connectors.accelerator_connector import (
        _PRECISION_INPUT,
    )


class Trainer:
    def _accelerator_and_devices(self) -> tuple[str, int | list[int]]:
        """Translate the configured PyTorch device to Lightning options."""
        import torch

        device = torch.device(get_device())
        devices = (
            [device.index] if device.type == "cuda" and device.index is not None else 1
        )
        return device.type, devices

    def __init__(self, prefix: Optional[str] = None):
        """
        Initialize Trainer.

        - prefix (str, optional): Prefix to add to checkpoint names.
        """

        import lightning.pytorch as pl
        import torch

        self.prefix = prefix
        self.cfg = get_config()
        precision = self.cfg.train.precision
        if precision is None:
            precision = "16-mixed" if self.cfg.train.mixed_precision else "32-true"
        # Lightning validates configured precision strings when creating its trainer.
        self.precision = cast("_PRECISION_INPUT", precision)
        matmul_precision = self.cfg.train.matmul_precision
        if matmul_precision not in ("highest", "high", "medium"):
            raise ValueError("train.matmul_precision must be highest, high, or medium")
        torch.set_float32_matmul_precision(matmul_precision)
        if self.cfg.train.seed is not None:
            pl.seed_everything(self.cfg.train.seed, workers=True)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.cfg.train.seed)

        if self.cfg.train.deterministic:
            # should also set num_workers = 0 or 1
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def run(self):
        """
        Run training as specified in configuration.
        """
        import lightning.pytorch as pl
        from lightning.pytorch.callbacks import ModelCheckpoint
        from lightning.pytorch.loggers import TensorBoardLogger
        import torch

        from britekit.core.data_module import DataModule
        from britekit.core.training_progress import TrainingProgressBar
        from britekit.models import model_loader

        if self.cfg.train.load_ckpt_path and self.cfg.train.init_backbone_ckpt_path:
            raise ValueError(
                "Use only one of load_ckpt_path and init_backbone_ckpt_path"
            )

        trainable_stages = self.cfg.train.backbone_trainable_stages
        if trainable_stages is not None and self.cfg.train.freeze_backbone:
            raise ValueError(
                "Use only one of freeze_backbone and backbone_trainable_stages"
            )

        # load all the data once for performance, then split as needed in each fold
        dm = DataModule()

        val_rocs = []
        for k in range(self.cfg.train.num_folds):
            logger = TensorBoardLogger(
                save_dir="logs",
                name=None if self.cfg.train.num_folds == 1 else f"fold-{k}",
                default_hp_metric=False,
            )
            version = (
                logger.version
                if isinstance(logger.version, int)
                else str(logger.version)
            )

            if self.cfg.train.deterministic:
                deterministic = "warn"
            else:
                deterministic = False

            if self.prefix is None:
                filename = f"v{version}-e{{epoch}}"
            else:
                filename = f"{self.prefix}-v{version}-e{{epoch}}"

            dm.prepare_fold(k)

            accelerator, devices = self._accelerator_and_devices()
            trainer = pl.Trainer(
                devices=devices,
                accelerator=accelerator,
                callbacks=[
                    ModelCheckpoint(
                        save_top_k=self.cfg.train.save_last_n,
                        mode="max",
                        monitor="epoch",
                        filename=filename,
                        auto_insert_metric_name=False,
                    ),
                    TrainingProgressBar(refresh_rate=10),
                ],
                deterministic=deterministic,
                max_epochs=self.cfg.train.num_epochs,
                precision=self.precision,
                logger=logger,
                limit_val_batches=0 if dm.val_data is None else 1.0,
            )

            # create model inside loop so parameters are reset for each fold,
            # and so metrics are tracked correctly
            if self.cfg.train.load_ckpt_path:
                model = model_loader.load_from_checkpoint(
                    self.cfg.train.load_ckpt_path,
                    multi_label=self.cfg.train.multi_label,
                )
            else:
                model = model_loader.load_new_model(
                    dm.train_class_names,
                    dm.train_class_codes,
                    dm.train_class_alt_names,
                    dm.train_class_alt_codes,
                    dm.num_train_specs,
                )

            if self.cfg.train.init_backbone_ckpt_path:
                model_loader.initialize_backbone(
                    model,
                    self.cfg.train.init_backbone_ckpt_path,
                    allow_class_change=True,
                )
            if trainable_stages is not None:
                from britekit.models.bknet import BKNetModel

                if not isinstance(model, BKNetModel):
                    raise ValueError("backbone_trainable_stages requires a BKNet model")
                model.freeze_backbone_except_last_stages(trainable_stages)
            elif self.cfg.train.freeze_backbone:
                model.freeze_backbone()

            model.set_class_weights(dm.class_weights())

            if self.cfg.train.compile:
                # Keep Lightning steps/logging outside compilation; their changing
                # Python state otherwise causes repeated graph specialization.
                # Compiling forward also compiles its autograd backward, without
                # wrapping the module or changing checkpoint parameter names.
                model.forward = torch.compile(model.forward)

            # force the log directory to be created, then save model descriptions
            trainer.logger.experiment
            out_path = Path(trainer.logger.log_dir) / "backbone.txt"
            with open(out_path, "w") as out_file:
                out_file.write(f"=== {self.cfg.train.model_type} ===\n\n")
                out_file.writelines([str(model.backbone)])

            inspector = ModelInspector(model.backbone)
            inspector.register_hooks()

            input_shape = (
                1,
                1,
                self.cfg.audio.spec_height,
                self.cfg.audio.spec_width,
            )
            x = torch.randn(*input_shape).to(model.device)
            try:
                probe_backbone(model.backbone, x)
            finally:
                inspector.remove()

            out_path = Path(trainer.logger.log_dir) / "backbone-shapes.txt"
            with open(out_path, "w") as out_file:
                out_file.write(f"=== {self.cfg.train.model_type} ===\n\n")
                inspector.print_report(file=out_file)

            out_path = Path(trainer.logger.log_dir) / "head.txt"
            with open(out_path, "w") as out_file:
                if self.cfg.train.head_type is None:
                    out_file.write("=== Default Head ===\n\n")
                else:
                    out_file.write(f"=== {self.cfg.train.head_type} ===\n\n")
                out_file.writelines([str(model.head)])

            # Save audio preprocessing and training parameters in YAML format.
            info_str = yaml.dump(
                {
                    "audio": cfg_to_pure(model.cfg.audio),
                    "train": cfg_to_pure(model.cfg.train),
                },
                sort_keys=False,
            )
            info_str = "# Audio and training parameters in YAML format\n" + info_str
            out_path = Path(trainer.logger.log_dir) / "config.yaml"
            with open(out_path, "w") as out_file:
                out_file.write(info_str)

            # run training and optionally test
            trainer.fit(model, dm)

            if self.cfg.train.test_data is not None:
                trainer.test(model, dm)

            # save stats from k-fold cross-validation
            if self.cfg.train.num_folds > 1 and "val_roc" in trainer.callback_metrics:
                val_rocs.append(float(trainer.callback_metrics["val_roc"]))

        if val_rocs:
            import math
            import numpy as np

            mean = float(np.mean(val_rocs))
            std = float(np.std(val_rocs, ddof=1)) if len(val_rocs) > 1 else 0.0
            n = len(val_rocs)
            se = std / math.sqrt(n) if n > 1 else 0.0
            ci95 = 1.96 * se  # 95% CI using normal approximation

            logging.info("Using micro-averaged ROC AUC")
            scores_str = ", ".join(f"{v:.4f}" for v in val_rocs)
            logging.info(f"folds: {scores_str}")
            logging.info(f"mean: {mean:.4f}")
            logging.info(f"standard deviation: {std:.4f}")
            logging.info(f"95% confidence interval: {mean-ci95:.4f} to {mean+ci95:.4f}")

    def find_lr(self, num_batches: int = 100):
        """
        Suggest a learning rate and produce a plot.
        """
        import lightning.pytorch as pl
        from lightning.pytorch.tuner import Tuner

        from britekit.core.data_module import DataModule
        from britekit.core.training_progress import TrainingProgressBar
        from britekit.models import model_loader

        dm = DataModule()
        dm.prepare_fold(0)

        accelerator, devices = self._accelerator_and_devices()
        trainer = pl.Trainer(
            devices=devices,
            accelerator=accelerator,
            callbacks=[
                TrainingProgressBar(refresh_rate=10),
            ],
            deterministic=self.cfg.train.deterministic,
            max_epochs=1,
            precision=self.precision,
        )

        model = model_loader.load_new_model(
            dm.train_class_names,
            dm.train_class_codes,
            dm.train_class_alt_names,
            dm.train_class_alt_codes,
            dm.num_train_specs,
        )

        tuner = Tuner(trainer)
        lr_finder = tuner.lr_find(
            model, datamodule=dm, min_lr=1e-7, max_lr=10, num_training=num_batches
        )

        assert lr_finder is not None
        return lr_finder.suggestion(), lr_finder.plot(suggest=True)
