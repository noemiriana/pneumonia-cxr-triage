"""Tests of the configuration file."""
import pytest


def test_derived_image_values(cfg):
    img = cfg["images"]
    assert img["crop_margin"] == (img["img_size"] - img["crop_size"]) // 2
    assert img["box_scale"] == pytest.approx(img["img_size"] / img["raw_size"])


def test_crop_is_smaller_than_image(cfg):
    assert cfg["images"]["crop_size"] < cfg["images"]["img_size"]


def test_paths_cover_all_splits_and_models(cfg):
    assert set(cfg["paths"]["npz"]) == {"train", "val", "test"}
    assert set(cfg["paths"]["ckpt"]) == {"baseline", "balanced", "crop"}
