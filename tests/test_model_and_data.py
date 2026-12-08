"""Tests of the model, the loss weight and the image transforms."""
import numpy as np
import pytest
import torch

from pneumonia.data import PneumoniaDataset, build_transform
from pneumonia.model import build_model
from pneumonia.train import make_pos_weight, set_seed


def test_model_output_shape():
    """A batch of 4 grayscale 224x224 images gives 4 logits."""
    model = build_model(pretrained=False).eval()
    assert model(torch.zeros(4, 1, 224, 224)).shape == (4, 1)


def test_model_accepts_cropped_images():
    """The border-crop experiment feeds 190x190 images to the same architecture."""
    model = build_model(pretrained=False).eval()
    assert model(torch.zeros(2, 1, 190, 190)).shape == (2, 1)


def test_first_layer_is_single_channel():
    assert build_model(pretrained=False).conv1.in_channels == 1


def test_pos_weight_is_negatives_over_positives():
    y = np.array([0] * 30 + [1] * 10)
    assert make_pos_weight(y, torch.device("cpu")).item() == pytest.approx(3.0)


def test_same_seed_gives_same_initial_weights():
    """Requirement: experiments start from identical conditions."""
    set_seed(1)
    a = build_model(pretrained=False).fc.weight.clone()
    set_seed(1)
    b = build_model(pretrained=False).fc.weight.clone()
    assert torch.equal(a, b)


def make_dataset(cfg, **transform_args):
    X = np.full((2, 224, 224), 128, dtype=np.uint8)
    y = np.array([0, 1], dtype=np.uint8)
    return PneumoniaDataset(X, y, build_transform(0.5, 0.25, cfg, **transform_args))


def test_normalization_is_applied(cfg):
    img, _ = make_dataset(cfg, train=False)[0]
    expected = (128 / 255 - 0.5) / 0.25
    assert img.mean().item() == pytest.approx(expected, abs=1e-4)


def test_no_augmentation_at_evaluation(cfg):
    """Requirement: validation and test images are never randomly transformed."""
    ds = make_dataset(cfg, train=False)
    assert torch.equal(ds[0][0], ds[0][0])


def test_augmentation_is_random_in_training(cfg):
    ds = make_dataset(cfg, train=True)
    assert not torch.equal(ds[0][0], ds[0][0])


def test_crop_and_label_shapes(cfg):
    img, label = make_dataset(cfg, train=False, crop=190)[0]
    assert img.shape == (1, 190, 190)
    assert label.shape == (1,)
