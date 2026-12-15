"""Training curves and prediction maps."""
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..dataset import Multi_ISSLIDE


def plot_history(history, loss_name="loss", train_label="train", val_label="val", n_cols=3):
    """Plot the loss and every metric of history, train vs validation."""
    epochs = range(1, len(history["train_loss"]) + 1)
    metric_names = list(history["train_metrics"][0])
    n_plots = 1 + len(metric_names)
    n_rows = -(-n_plots // n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows))
    axes = axes.ravel()
    axes[0].plot(epochs, history["train_loss"], label=train_label)
    axes[0].plot(epochs, history["val_loss"], label=val_label)
    axes[0].set_title(loss_name)
    for ax, name in zip(axes[1:], metric_names):
        ax.plot(epochs, [m[name] for m in history["train_metrics"]], label=train_label)
        ax.plot(epochs, [m[name] for m in history["val_metrics"]], label=val_label)
        ax.set_title(name)
        ax.set_ylim(0, 1)
    for ax in axes[:n_plots]:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    for ax in axes[n_plots:]:
        ax.axis("off")
    axes[0].legend()
    fig.tight_layout()
    plt.show()
    return fig


# Validation (Queyras) interferograms shown by plot_samples and plot_predictions:
# (location, baseline in days, reference date). The same triplet is found in every
# dataset mode, so the ResUNet and ResUTAE notebooks show exactly the same places.
VIS_SAMPLES = [
    ("152_36", 18, "2018-08-13"),
    ("180_6", 12, "2018-08-25"),
    ("164_44", 6, "2018-07-20"),
    ("141_8", 12, "2018-08-13"),
]


def plot_samples(dataset, samples=VIS_SAMPLES):
    """Show the data of each sample: [SPOT image,] InSAR wrapped phase, coherence and ground truth.

    dataset : an ISSLIDEDataset or a Multi_ISSLIDE, e.g. train_loader.dataset
    samples : list of (location, baseline_days, ref_date) triplets, one row each
    """
    return _plot_rows(dataset, samples)


def plot_predictions(model, dataset, samples=VIS_SAMPLES, device="cpu", threshold=0.5):
    """Same as plot_samples, plus the predicted probability and the thresholded prediction.

    dataset  : an ISSLIDEDataset (model(x)) or a Multi_ISSLIDE (model(x_sar, x_spot)),
               e.g. val_loader.dataset
    samples  : list of (location, baseline_days, ref_date) triplets, one row each.
               In a stacked mode, the sequence containing this interferogram is fed to the
               model, and the phase / coherence of this interferogram are shown.
    """
    return _plot_rows(dataset, samples, model, device, threshold)


@torch.no_grad()
def _plot_rows(dataset, samples, model=None, device="cpu", threshold=0.5):
    """One row per sample: [SPOT,] phase, coherence, ground truth[, probability, prediction]."""
    multimodal = isinstance(dataset, Multi_ISSLIDE)
    stacked = dataset.mode != "single"
    titles = ["InSAR wrapped phase (rad)",
              "InSAR coherence",
              "Ground truth: moving areas" + ("\n(union over the sequence)" if stacked else "")]
    if model is not None:
        model.eval()
        titles += ["Predicted probability\nof movement", f"Predicted moving areas\n(probability > {threshold})"]
    if multimodal:
        titles = ["SPOT 6/7 optical image\n(RGB, 2018)"] + titles
    n_cols = len(titles)

    fig, axes = plt.subplots(len(samples), n_cols, figsize=(2.75 * n_cols + 0.25, 2.9 * len(samples)), squeeze=False)
    for row, sample in zip(axes, samples):
        idx, pos = dataset.locate(*sample)
        if multimodal:
            x_sar, x_spot, y = dataset[idx]
            row[0].imshow(x_spot.permute(1, 2, 0).numpy(), extent=[0, 100, 100, 0])   # RGB, any resolution
        else:
            x_sar, y = dataset[idx]
        frame = x_sar if x_sar.dim() == 3 else x_sar[pos]                  # (3, H, W) of this interferogram
        phase = torch.atan2(frame[1], frame[0])                            # channels: cos, sin, coherence
        images = [phase, frame[2], y[0]]                                   # y[0]: union of the masks in a stacked mode
        cmaps = ["hsv", "gray", "gray"]                                    # hsv: cyclic, -pi and pi have the same colour
        ranges = [(-np.pi, np.pi), (0, 1), (0, 1)]
        if model is not None:
            inputs = (x_sar, x_spot) if multimodal else (x_sar,)
            prob = torch.sigmoid(model(*[x[None].to(device) for x in inputs]))[0, 0].cpu()
            images += [prob, (prob > threshold).float()]
            cmaps += ["magma", "gray"]
            ranges += [(0, 1), (0, 1)]
        sar_axes = row[1:] if multimodal else row
        for ax, img, cmap, (vmin, vmax) in zip(sar_axes, images, cmaps, ranges):
            ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
        cbar = fig.colorbar(sar_axes[0].images[0], ax=sar_axes[0], fraction=0.046, ticks=[-np.pi, 0, np.pi])
        cbar.ax.set_yticklabels(["-π", "0", "π"])
        fig.colorbar(sar_axes[1].images[0], ax=sar_axes[1], fraction=0.046)
        if model is not None:
            fig.colorbar(sar_axes[3].images[0], ax=sar_axes[3], fraction=0.046)

        d = dataset.info(idx)[pos]
        label = f"{d['park']} {d['location']}\n{d['baseline_days']}d {d['ref_date']}"
        if stacked:
            label += f"\n(sequence of {x_sar.shape[0]})"
        row[0].set_ylabel(label, fontsize=8)
    for ax, t in zip(axes[0], titles):
        ax.set_title(t, fontsize=9)
    fig.tight_layout()
    plt.show()
    return fig
