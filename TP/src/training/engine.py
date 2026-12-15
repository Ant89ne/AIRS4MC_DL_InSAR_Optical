"""Generic training / evaluation epoch and checkpointing."""
import os

import torch
from tqdm.auto import tqdm

from .metrics import compute_metrics, confusion_counts


def run_epoch(model, loader, criterion, device, optimizer=None,
              threshold=0.5, desc=""):
    """Train for one epoch if an optimizer is given, otherwise evaluate.

    loader : batches (x, y) from ISSLIDEDataset; the model is called as model(x)
    Returns (mean loss, metrics dict).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    counts = torch.zeros(4, dtype=torch.long)       # pixel counts: TP, FP, FN, TN

    bar = tqdm(loader, desc=desc, leave=False)
    with torch.set_grad_enabled(training):
        for x, y in bar:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * y.size(0)
            n += y.size(0)
            counts += torch.tensor(confusion_counts(logits, y, threshold))
            bar.set_postfix(loss=f"{total_loss / n:.4f}")

    return total_loss / n, compute_metrics(*counts.tolist())


def new_history():
    return {"train_loss": [], "val_loss": [], "train_metrics": [], "val_metrics": []}


def storable_config(config):
    """Copy of config where functions (e.g. a transform) are replaced by their name,
    so that it can be saved in a checkpoint and reloaded by torch.load."""
    return {k: getattr(v, "__name__", repr(v)) if callable(v) else v for k, v in (config or {}).items()}


def save_checkpoint(path, epoch, model, optimizer, history, config=None):
    """Save model, optimizer, epoch and history (overwrites path)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "config": storable_config(config),
    }, path)


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    """Load weights (and optimizer state) in place. Returns the checkpoint dict."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt
