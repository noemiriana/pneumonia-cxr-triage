"""Tests of the train / validation / test split."""
import pytest

from pneumonia.data import make_split


def test_no_patient_in_two_splits(fake_patients):
    """Requirement: a patient never appears in more than one split (no data leakage)."""
    split_df = make_split(fake_patients, holdout_size=0.30, seed=42)
    assert not split_df["patientId"].duplicated().any()
    assert set(split_df["patientId"]) == set(fake_patients["patientId"])   # nobody is lost


def test_split_sizes_are_70_15_15(fake_patients):
    """Requirement: the split is 70% train, 15% validation, 15% test."""
    counts = make_split(fake_patients, 0.30, 42)["split"].value_counts()
    assert counts["train"] == pytest.approx(1400, abs=2)
    assert counts["val"] == pytest.approx(300, abs=2)
    assert counts["test"] == pytest.approx(300, abs=2)


def test_split_is_stratified(fake_patients):
    """Requirement: pneumonia rate and AP share are the same in the three splits."""
    split_df = make_split(fake_patients, 0.30, 42)
    pneumonia_rate = split_df.groupby("split")["Target"].mean()
    ap_share = split_df.assign(is_ap=split_df["view_position"] == "AP").groupby("split")["is_ap"].mean()
    assert pneumonia_rate.max() - pneumonia_rate.min() < 0.02
    assert ap_share.max() - ap_share.min() < 0.02


def test_split_is_reproducible(fake_patients):
    """Requirement: the same seed always gives the same split; a different seed gives another one."""
    a = make_split(fake_patients, 0.30, 42)
    b = make_split(fake_patients, 0.30, 42)
    c = make_split(fake_patients, 0.30, 7)
    assert a.reset_index(drop=True).equals(b.reset_index(drop=True))
    assert set(a[a["split"] == "test"]["patientId"]) != set(c[c["split"] == "test"]["patientId"])
