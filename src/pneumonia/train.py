"""Training and inference loops."""
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from pneumonia.model import build_model


def get_device():
    """GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """Fix all random seeds for (approximately) reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_pos_weight(y_train, device):
    """Weight of the positive class = negatives / positives, computed on the TRAINING labels.
    It makes errors on the rare positive class count more in the loss."""
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    return torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)


def train_one_epoch(model, loader, criterion, optimizer, scaler):
    """One pass over the training set. Returns the mean loss."""
    device = next(model.parameters()).device
    model.train()
    total_loss = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()                                              # 1. reset gradients
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            loss = criterion(model(imgs), labels)                          # 2-3. prediction + loss
        scaler.scale(loss).backward()                                      # 4. backpropagation
        scaler.step(optimizer)                                             # 5. update weights
        scaler.update()
        total_loss += loss.item() * len(imgs)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion=None):
    """Return (mean loss or None, predicted probabilities, true labels)."""
    device = next(model.parameters()).device
    model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(imgs).float()
        if criterion is not None:
            total_loss += criterion(logits, labels).item() * len(imgs)
        all_probs.append(torch.sigmoid(logits).cpu())                      # logit -> probability
        all_labels.append(labels.cpu())
    probs = torch.cat(all_probs).numpy().ravel()
    labels = torch.cat(all_labels).numpy().ravel().astype(int)
    loss = total_loss / len(loader.dataset) if criterion is not None else None
    return loss, probs, labels


def train_model(name, train_loader, val_loader, criterion, cfg, retrain=False, pretrained=True):
    """Train with early stopping on validation loss and save the best weights to Drive.
    If a checkpoint already exists (and retrain is False) it is loaded instead of training.
    Returns (model, history); history is None when a checkpoint was loaded."""
    t = cfg["training"]
    device = get_device()
    set_seed(t["seed"])                              # same initialization for every experiment
    model = build_model(pretrained=pretrained).to(device)
    ckpt = cfg["paths"]["ckpt"][name]

    if os.path.exists(ckpt) and not retrain:
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"[{name}] checkpoint loaded, training skipped.")
        return model, None

    optimizer = torch.optim.Adam(model.parameters(), lr=t["learning_rate"])
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))   # mixed precision
    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_loss, epochs_without_improvement = float("inf"), 0

    for epoch in range(1, t["max_epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_probs, val_labels = evaluate(model, val_loader, criterion)
        val_auc = roc_auc_score(val_labels, val_probs)
        for key, value in zip(history, [train_loss, val_loss, val_auc]):
            history[key].append(value)
        print(f"[{name}] epoch {epoch:2d} | train loss {train_loss:.4f} | "
              f"val loss {val_loss:.4f} | val AUC {val_auc:.4f}")

        if val_loss < best_loss:                     # new best model: save it
            best_loss, epochs_without_improvement = val_loss, 0
            torch.save(model.state_dict(), ckpt)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= t["patience"]:   # early stopping
                print(f"[{name}] early stopping.")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))   # back to the best epoch
    return model, history
