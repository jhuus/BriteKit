"""Threshold weighting changes teacher-frame influence, not its soft targets."""

import pytest
import torch
from torch.nn import functional as F

from britekit.core.base_config import BaseConfig
from britekit.core.config_loader import get_config, set_base_config
from britekit.models.base_model import BaseModel


@pytest.fixture
def model():
    cfg = BaseConfig()
    cfg.train.frame_loss_weight = 1.0
    cfg.train.distillation_temperature = 1.0
    set_base_config(cfg)
    model = BaseModel(
        "test",
        "basic_sed",
        1,
        ["A", "B", "C"],
        ["a", "b", "c"],
        ["", "", ""],
        ["", "", ""],
        1,
        True,
    )
    yield model
    set_base_config(BaseConfig())


def calc(model, logits, teacher_frames, **kwargs):
    batch, classes, _ = logits.shape
    segments = torch.zeros(batch, classes)
    return model._calc_loss(
        segments,
        logits,
        segments,
        segments,
        teacher_frame_labels=teacher_frames,
        frame_label_mask=torch.zeros(batch),
        **kwargs,
    )


@pytest.mark.parametrize("enabled,weight", [(False, 0.2), (True, 1.0)])
def test_baseline_and_unit_weight_match_original_values_and_gradients(
    model, enabled, weight
):
    model.cfg.train.teacher_frame_reweight = enabled
    model.cfg.train.teacher_frame_negative_weight = weight
    model.cfg.train.distillation_temperature = 2.0
    model.cfg.train.frame_loss_weight = 0.3
    logits = torch.tensor([[[0.8, -1.1], [-0.7, 2.0], [0.1, -0.2]]], requires_grad=True)
    teacher = torch.tensor([[[0.02, 0.8, 0.3], [0.7, 0.05, 0.4]]])
    targets = torch.sigmoid(torch.logit(teacher) / 2)
    frame_loss = (
        F.binary_cross_entropy_with_logits(
            logits.transpose(1, 2) / 2, targets, reduction="none"
        ).mean(dim=(1, 2))
        * 4
    )
    segment_loss = F.binary_cross_entropy_with_logits(
        torch.zeros(1, 3), torch.zeros(1, 3)
    )
    expected = (0.7 * segment_loss + 0.3 * frame_loss).mean()
    actual = calc(model, logits, teacher)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits)[0],
        torch.autograd.grad(expected, logits)[0],
        rtol=0,
        atol=0,
    )


def test_weighting_is_per_class_frame_retains_soft_targets_and_boundary(model):
    model.cfg.train.teacher_frame_reweight = True
    model.cfg.train.teacher_frame_negative_threshold = 0.25
    model.cfg.train.teacher_frame_negative_weight = 0.5
    logits = torch.tensor([[[0.8, -1.1], [-0.7, 2.0], [0.1, -0.2]]], requires_grad=True)
    teacher = torch.tensor([[[0.1, 0.25, 0.8], [0.6, 0.2, 0.05]]])
    weights = torch.tensor([[[0.5, 1.0, 1.0], [1.0, 0.5, 0.5]]])
    expected = (
        F.binary_cross_entropy_with_logits(
            logits.transpose(1, 2), teacher, reduction="none"
        )
        * weights
    ).mean()
    actual = calc(model, logits, teacher)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0]
    )
    # Reweighting does not move the optimum away from an interior soft target.
    matching = torch.logit(teacher).transpose(1, 2).requires_grad_()
    calc(model, matching, teacher).backward()
    torch.testing.assert_close(
        matching.grad, torch.zeros_like(matching), atol=1e-8, rtol=0
    )


def test_interpolation_precedes_threshold_and_threshold_precedes_temperature(model):
    model.cfg.train.teacher_frame_reweight = True
    model.cfg.train.teacher_frame_negative_threshold = 0.2
    model.cfg.train.teacher_frame_negative_weight = 0.3
    model.cfg.train.distillation_temperature = 2.0
    logits = torch.tensor([[[1.0, -1.0, 0.5, -0.5]]], requires_grad=True)
    teacher = torch.tensor([[[0.04], [0.64]]])
    interpolated = torch.tensor([[[0.04], [0.19], [0.49], [0.64]]])
    weights = torch.tensor([[[0.3], [0.3], [1.0], [1.0]]])
    targets = torch.sigmoid(torch.logit(interpolated) / 2)
    expected = (
        F.binary_cross_entropy_with_logits(
            logits.transpose(1, 2) / 2, targets, reduction="none"
        )
        * weights
    ).mean() * 4
    torch.testing.assert_close(calc(model, logits, teacher), expected)


def test_hard_and_missing_teacher_masks_are_unaffected(model):
    model.cfg.train.teacher_frame_reweight = True
    model.cfg.train.teacher_frame_negative_weight = 0.2
    model.cfg.train.frame_loss_weight = 0.4
    model.cfg.train.distillation_weight = 0.7
    segment_logits = torch.tensor([[0.5], [-0.3], [0.9]])
    frame_logits = torch.tensor([[[0.3, -0.9]], [[0.5, 0.7]], [[-0.2, 0.8]]])
    hard_segments = torch.tensor([[1.0], [0.0], [1.0]])
    hard_frames = torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]], [[1.0], [1.0]]])
    teacher_frames = torch.full((3, 2, 1), 0.05)
    teacher_segments = torch.full((3, 1), 0.6)
    masks = torch.tensor([1.0, 0.0, 0.0])
    available = torch.tensor([1.0, 1.0, 0.0])

    def loss():
        return model._calc_loss(
            segment_logits,
            frame_logits,
            hard_segments,
            hard_segments,
            hard_frames,
            teacher_segments,
            teacher_frames,
            frame_label_mask=masks,
            teacher_target_mask=available,
        )

    weighted = loss()
    model.cfg.train.teacher_frame_reweight = False
    baseline = loss()
    # Only sample 1 uses teacher frames: sample 0 has hard frames, sample 2
    # lacks a teacher. Segment distillation is identical in both calculations.
    removed = F.binary_cross_entropy_with_logits(
        frame_logits[1].transpose(0, 1), teacher_frames[1]
    ) * (1 - 0.2)
    torch.testing.assert_close(baseline - weighted, 0.4 * removed / 3)


def test_zero_weight_suppresses_only_low_target_gradients_at_404_classes(model):
    model.cfg.train.teacher_frame_reweight = True
    model.cfg.train.teacher_frame_negative_threshold = 0.1
    model.cfg.train.teacher_frame_negative_weight = 0
    names = [str(i) for i in range(404)]
    model = BaseModel("test", "basic_sed", 1, names, names, names, names, 1, True)
    logits = torch.zeros(2, 404, 3, requires_grad=True)
    teacher = torch.full((2, 3, 404), 0.02)
    teacher[:, :, 0] = 0.8
    loss = calc(model, logits, teacher)
    loss.backward()
    assert torch.isfinite(loss)
    assert (logits.grad[:, 0] < 0).all()
    assert (logits.grad[:, 1:] == 0).all()


@pytest.mark.parametrize(
    "field", ["teacher_frame_negative_threshold", "teacher_frame_negative_weight"]
)
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_configuration_rejected(model, field, value):
    setattr(model.cfg.train, field, value)
    with pytest.raises(ValueError, match=field):
        BaseModel("test", None, 1, ["A"], ["a"], [""], [""], 1, True)


def test_training_metadata_records_settings_and_config_defaults_off(model):
    model.cfg.train.teacher_frame_reweight = True
    model.cfg.train.teacher_frame_negative_threshold = 0.2
    model.cfg.train.teacher_frame_negative_weight = 0.4
    checkpoint = {"epoch": 0}
    model.on_save_checkpoint(checkpoint)
    saved = checkpoint["training_cfg"]["train"]
    assert saved["teacher_frame_reweight"] is True
    assert saved["teacher_frame_negative_threshold"] == 0.2
    assert saved["teacher_frame_negative_weight"] == 0.4
    assert BaseConfig().train.teacher_frame_reweight is False


def test_example_yaml_loads(model):
    cfg = get_config("cfg_teacher_frame_reweight.yaml")
    assert cfg.train.teacher_frame_reweight
    assert cfg.train.teacher_frame_negative_threshold == 0.1
    assert cfg.train.teacher_frame_negative_weight == 0.5
