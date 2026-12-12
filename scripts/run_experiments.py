"""Run the full pipeline: data preparation, three experiments, comparison and final test evaluation.

Usage (Colab, after mounting Drive and setting KAGGLE_API_TOKEN):
    python scripts/run_experiments.py            # reuses saved checkpoints if they exist
    python scripts/run_experiments.py --retrain  # trains everything again
"""
import argparse
import os

import pandas as pd
import torch.nn as nn

from pneumonia import data
from pneumonia.config import load_config
from pneumonia.evaluate import per_view_thresholds, report
from pneumonia.train import evaluate as predict
from pneumonia.train import get_device, make_pos_weight, train_model


def main(retrain):
    cfg = load_config()
    p, crop = cfg["paths"], cfg["images"]["crop_size"]
    device = get_device()
    results_dir = f"{p['project_dir']}/results"
    os.makedirs(results_dir, exist_ok=True)

    # ---------- 1. data ----------
    caches = [p["meta_csv"], p["labels_csv"], p["class_info_csv"], *p["npz"].values()]
    if not all(os.path.exists(c) for c in caches):          # raw DICOMs are needed only if a cache is missing
        data.download_dataset(cfg)
        data.copy_label_files(cfg)

    patients = data.build_patient_table(cfg)
    split_df = data.load_or_make_split(patients, cfg)
    for split in data.SPLITS:
        data.preprocess_split(split_df, split, cfg)

    arrays = {s: data.load_split_arrays(s, cfg) for s in data.SPLITS}       # (X, y, ids)
    view_lookup = split_df.set_index("patientId")["view_position"]
    views = {s: view_lookup.loc[arrays[s][2]].values for s in data.SPLITS}
    X_train, y_train, _ = arrays["train"]
    X_val, y_val, _ = arrays["val"]
    X_test, y_test, _ = arrays["test"]

    stats = data.load_or_compute_norm_stats(X_train, cfg)    # TRAIN only
    mean, std = stats["mean"], stats["std"]

    # ---------- 2. loaders ----------
    def tf(train, crop_size=None):
        return data.build_transform(mean, std, cfg, train=train, crop=crop_size)

    loaders = {
        "full_train": data.make_loader(X_train, y_train, tf(True), cfg, shuffle=True),
        "full_val": data.make_loader(X_val, y_val, tf(False), cfg),
        "full_test": data.make_loader(X_test, y_test, tf(False), cfg),
        "crop_train": data.make_loader(X_train, y_train, tf(True, crop), cfg, shuffle=True),
        "crop_val": data.make_loader(X_val, y_val, tf(False, crop), cfg),
        "crop_test": data.make_loader(X_test, y_test, tf(False, crop), cfg),
        "balanced_train": data.make_loader(
            X_train, y_train, tf(True), cfg,
            sampler=data.make_balanced_sampler(y_train, views["train"], cfg["training"]["seed"])),
    }

    # ---------- 3. experiments ----------
    weighted = nn.BCEWithLogitsLoss(pos_weight=make_pos_weight(y_train, device))
    plain = nn.BCEWithLogitsLoss()        # balanced sampling already balances the classes: no pos_weight
    experiments = {                       # name -> (input type, training loader, loss)
        "baseline": ("full", loaders["full_train"], weighted),
        "balanced": ("full", loaders["balanced_train"], plain),
        "crop": ("crop", loaders["crop_train"], weighted),
    }

    models, val_probs = {}, {}
    for name, (kind, train_loader, criterion) in experiments.items():
        models[name], _ = train_model(name, train_loader, loaders[f"{kind}_val"], criterion, cfg,
                                      retrain=retrain)
        _, val_probs[name], _ = predict(models[name], loaders[f"{kind}_val"])

    # ---------- 4. comparison on the VALIDATION set (same recall target in each view) ----------
    y_val_int = y_val.astype(int)
    target = cfg["evaluation"]["recall_target"]
    thresholds = {name: per_view_thresholds(y_val_int, probs, views["val"], target=target)
                  for name, probs in val_probs.items()}
    comparison = pd.concat({name: report(probs, y_val_int, views["val"], thresholds[name])
                            for name, probs in val_probs.items()}, names=["model"])
    print("\n=== Validation set ===\n", comparison)
    comparison.to_csv(f"{results_dir}/validation_comparison.csv")

    # ---------- 5. final evaluation on the TEST set (thresholds from validation) ----------
    y_test_int = y_test.astype(int)
    final = {}
    for name, kind in [("baseline", "full"), ("crop", "crop")]:
        _, probs, _ = predict(models[name], loaders[f"{kind}_test"])
        final[name] = report(probs, y_test_int, views["test"], thresholds[name])
    final_df = pd.concat(final, names=["model"])
    print("\n=== Test set ===\n", final_df)
    final_df.to_csv(f"{results_dir}/test_results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="train again even if checkpoints exist")
    main(parser.parse_args().retrain)
