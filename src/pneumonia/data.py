"""Data handling: download, patient table, split, preprocessing, normalization, PyTorch datasets."""
import os
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch
import torchvision.transforms as T
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

SPLITS = ["train", "val", "test"]


# ---------------------------------------------------------------------------
# 1. Download and DICOM reading
# ---------------------------------------------------------------------------
def run(cmd):
    """Run a shell command and stop if it fails."""
    subprocess.run(cmd, shell=True, check=True)


def download_dataset(cfg):
    """Download and unzip the competition data to the local disk (only if not already there).
    Requires the KAGGLE_API_TOKEN environment variable."""
    p = cfg["paths"]
    if os.path.exists(p["img_dir"]):
        print("Raw data already on local disk.")
        return
    run(f"kaggle competitions download -c {p['competition']} -p {p['data_dir']}")
    run(f"unzip -q {p['data_dir']}/{p['competition']}.zip -d {p['data_dir']}")
    os.remove(f"{p['data_dir']}/{p['competition']}.zip")


def copy_label_files(cfg):
    """Copy the two label CSVs to Drive so they survive a Colab restart."""
    p = cfg["paths"]
    for name in ["stage_2_train_labels.csv", "stage_2_detailed_class_info.csv"]:
        target = f"{p['project_dir']}/{name}"
        if not os.path.exists(target):
            shutil.copy(f"{p['data_dir']}/{name}", target)


def parallel_map(fn, items, n_threads, desc=""):
    """Apply fn to every item using several threads, with a progress bar."""
    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        return list(tqdm(executor.map(fn, items), total=len(items), desc=desc))


def load_resized_dicom(patient_id, img_dir, size):
    """Read a DICOM image and downscale it to size x size (uint8)."""
    img = pydicom.dcmread(f"{img_dir}/{patient_id}.dcm").pixel_array
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)  # INTER_AREA: best for downscaling


def read_dicom_metadata(patient_id, img_dir):
    """Read only the DICOM header (no pixels) and return the fields of interest."""
    dcm = pydicom.dcmread(f"{img_dir}/{patient_id}.dcm", stop_before_pixels=True)
    return {"patientId": patient_id, "age": int(dcm.PatientAge), "sex": dcm.PatientSex,
            "view_position": dcm.ViewPosition, "rows": dcm.Rows, "cols": dcm.Columns}


# ---------------------------------------------------------------------------
# 2. Patient table
# ---------------------------------------------------------------------------
def build_patient_table(cfg):
    """One row per patient: target, number of boxes, detailed class and DICOM metadata."""
    p = cfg["paths"]
    labels = pd.read_csv(p["labels_csv"])                       # one row per bounding box
    class_info = pd.read_csv(p["class_info_csv"]).drop_duplicates("patientId")

    patients = (labels.groupby("patientId")
                      .agg(Target=("Target", "max"), n_boxes=("x", "count"))   # count ignores NaN
                      .reset_index()
                      .merge(class_info, on="patientId"))

    if os.path.exists(p["meta_csv"]):                            # metadata cached on Drive
        metadata = pd.read_csv(p["meta_csv"])
    else:
        read_fn = partial(read_dicom_metadata, img_dir=p["img_dir"])
        metadata = pd.DataFrame(parallel_map(read_fn, patients["patientId"],
                                             cfg["training"]["n_threads"], desc="metadata"))
        metadata.to_csv(p["meta_csv"], index=False)

    patients = patients.merge(metadata, on="patientId")
    patients.loc[patients["age"] > 100, "age"] = np.nan          # impossible ages are data-entry errors
    return patients


# ---------------------------------------------------------------------------
# 3. Train / validation / test split
# ---------------------------------------------------------------------------
def make_split(patients, holdout_size, seed):
    """Split patients into train / val / test, stratified on target x view position.
    holdout_size = fraction for val + test together (split equally): 0.30 -> 70/15/15."""
    strata = patients["Target"].astype(str) + "_" + patients["view_position"]
    train_df, holdout_df = train_test_split(patients, test_size=holdout_size,
                                            stratify=strata, random_state=seed)
    holdout_strata = holdout_df["Target"].astype(str) + "_" + holdout_df["view_position"]
    val_df, test_df = train_test_split(holdout_df, test_size=0.5,
                                       stratify=holdout_strata, random_state=seed)
    split_df = pd.concat([train_df.assign(split="train"),
                          val_df.assign(split="val"),
                          test_df.assign(split="test")])
    return split_df[["patientId", "Target", "view_position", "split"]]


def load_or_make_split(patients, cfg):
    """Load the split saved on Drive, or create and save it (so it stays fixed across runs)."""
    path = cfg["paths"]["split_csv"]
    if os.path.exists(path):
        return pd.read_csv(path).rename(columns={"proiezione": "view_position"})  # older files used the Italian name
    split_df = make_split(patients, cfg["split"]["holdout_size"], cfg["training"]["seed"])
    split_df.to_csv(path, index=False)
    return split_df


# ---------------------------------------------------------------------------
# 4. Preprocessing and loading of the arrays
# ---------------------------------------------------------------------------
def preprocess_split(split_df, split, cfg):
    """Resize all images of one split and save them as a single .npz (images, labels, ids)."""
    path = cfg["paths"]["npz"][split]
    if os.path.exists(path):
        print(f"{split}: already preprocessed.")
        return
    df = split_df[split_df["split"] == split]
    ids = df["patientId"].values
    load_fn = partial(load_resized_dicom, img_dir=cfg["paths"]["img_dir"],
                      size=cfg["images"]["img_size"])
    X = np.stack(parallel_map(load_fn, ids, cfg["training"]["n_threads"], desc=split))
    y = df["Target"].values.astype(np.uint8)
    np.savez(path, X=X, y=y, ids=ids)
    print(f"{split}: X {X.shape} saved.")


def load_split_arrays(split, cfg):
    """Load preprocessed images, labels and patient IDs of one split from Drive."""
    data = np.load(cfg["paths"]["npz"][split], allow_pickle=True)
    return data["X"], data["y"], data["ids"]


# ---------------------------------------------------------------------------
# 5. Normalization statistics (computed on the TRAIN set only)
# ---------------------------------------------------------------------------
def compute_norm_stats(X, chunk_size=1000):
    """Mean and std of the pixels of uint8 images X, scaled to [0, 1], computed in chunks
    to keep memory usage low. Uses var = E[x^2] - E[x]^2."""
    total, total_sq = 0.0, 0.0
    for i in range(0, len(X), chunk_size):
        chunk = X[i:i + chunk_size].astype(np.float64) / 255
        total += chunk.sum()
        total_sq += (chunk ** 2).sum()
    n = X.size
    mean = total / n
    return {"mean": float(mean), "std": float(np.sqrt(total_sq / n - mean ** 2))}


def load_or_compute_norm_stats(X_train, cfg):
    """Load the saved statistics, or compute them on the training images and save them."""
    path = cfg["paths"]["norm_json"]
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    stats = compute_norm_stats(X_train)
    with open(path, "w") as f:
        json.dump(stats, f)
    return stats


# ---------------------------------------------------------------------------
# 6. PyTorch datasets and loaders
# ---------------------------------------------------------------------------
class PneumoniaDataset(Dataset):
    """Preprocessed uint8 images (N, H, W) + binary labels."""

    def __init__(self, X, y, transform):
        self.X, self.y, self.transform = X, y, transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.X[idx]).float().div(255).unsqueeze(0)   # (1, H, W) in [0, 1]
        label = torch.tensor([self.y[idx]], dtype=torch.float32)           # shape (1,) for BCE loss
        return self.transform(img), label


def build_transform(mean, std, cfg, train=False, crop=None):
    """Augmentation only for training; optional central crop; normalization always."""
    aug = cfg["augmentation"]
    steps = []
    if train:
        steps.append(T.RandomAffine(degrees=aug["rotation"], translate=tuple(aug["translate"]),
                                    scale=tuple(aug["scale"])))
    if crop is not None:
        steps.append(T.CenterCrop(crop))
    steps.append(T.Normalize(mean=[mean], std=[std]))
    return T.Compose(steps)


def make_loader(X, y, transform, cfg, shuffle=False, sampler=None):
    """DataLoader with a fixed random generator for reproducibility."""
    t = cfg["training"]
    return DataLoader(PneumoniaDataset(X, y, transform), batch_size=t["batch_size"],
                      shuffle=shuffle, sampler=sampler, num_workers=t["num_workers"],
                      pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(t["seed"]))

def make_balanced_sampler(y, views, seed):
    """Sampler that draws the 4 groups (target x view position) with equal frequency.
    Weight of each image = 1 / size of its group."""
    groups = pd.Series(y.astype(str)) + "_" + pd.Series(views)
    weights = 1.0 / groups.map(groups.value_counts()).values
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))
