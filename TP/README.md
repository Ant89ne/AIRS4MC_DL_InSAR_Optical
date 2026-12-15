# TP — Multimodal and multitemporal deep learning on InSAR

The subject is in [`subjects/tp_subject.pdf`](subjects/tp_subject.pdf). This file explains how the code is organised and gives practical tips.

## Installation

```bash
python -m venv isslideEnv
source isslideEnv/bin/activate          # Windows: isslideEnv\Scripts\activate
pip install -r requirements.txt
```

For a GPU, install `torch` first, following https://pytorch.org/get-started/locally/. The notebooks select the device automatically (CUDA, then Apple MPS, then CPU).

The data is expected in `../Data/ISSLIDE_subset` (next to the `TP` folder). Another location can be given with the `root` argument of the datasets and of `get_dataloaders`.

## Structure

```
TP/
├── README.md
├── requirements.txt
├── subjects/tp_subject.pdf      the subject
├── train_resunet.ipynb          baseline: ResUNet on single interferograms
├── train_resutae.ipynb          baseline: ResUTAE on time series of interferograms
├── checkpoints/                 checkpoints written by the notebooks
└── src/                         shared code (do not modify it: import it)
    ├── dataset/
    │   ├── isslide_dataset.py       ISSLIDEDataset: InSAR only, batches (x, y)
    │   ├── isslide_multimodal.py    Multi_ISSLIDE: InSAR + SPOT, batches (x_sar, x_spot, y)
    │   └── dataset_utils.py         get_dataloaders(mode, batch_size, modality, config)
    ├── models/
    │   ├── res_unet.py              ResBlock, ResUNet
    │   ├── ltae.py                  LTAE2d (temporal attention)
    │   └── res_utae.py              ResUTAE
    └── training/
        ├── engine.py                run_epoch, save_checkpoint, load_checkpoint
        ├── metrics.py               precision, recall, F1, IoU, accuracy
        ├── plots.py                 plot_samples, plot_history, plot_predictions, VIS_SAMPLES
        └── wandb_logging.py         optional Weights & Biases logging
```

Everything used in the notebooks is importable from the package of each folder, e.g.

```python
from src.dataset import get_dataloaders
from src.models import ResUNet, ResUTAE, ResBlock, LTAE2d
from src.training import run_epoch, plot_predictions, VIS_SAMPLES
```

## Datasets and dataloaders

The PyTorch datasets and dataloaders are in `src/dataset`, for the SAR-only and the multimodal (SAR + SPOT) data:

```python
from src.dataset import get_dataloaders

train_loader, val_loader = get_dataloaders(mode, batch_size, modality="sar", config=CONFIG)   # or modality="both"
```

- `modality="sar"` (`ISSLIDEDataset`): batches `(x, y)`;
- `modality="both"` (`Multi_ISSLIDE`): batches `(x_sar, x_spot, y)`.

The training loader is the Vanoise, the validation loader the Queyras. `mode` sets how the interferograms are grouped into samples:

| `mode` | sample | `x` / `x_sar` | `x_spot` | samples per massif |
|---|---|---|---|---|
| `"single"` | one interferogram | `(3, 100, 100)` | `(3, 100, 100)` | 600 |
| `"timeseries"` | the 10 dates of one location and baseline | `(10, 3, 100, 100)` | `(3, 100, 100)` | 60 |
| `"multibaseline"` | the 3 baselines of one reference date | `(3, 3, 100, 100)` | `(3, 100, 100)` | 200 |

`y` is always `(1, 100, 100)`. In the stacked modes, it is the union of the masks of the sequence (1 where the pixel moves on at least one date). The batches add a first dimension `N` (batch size).

## The notebooks

`train_resunet.ipynb` and `train_resutae.ipynb` have the same sections: settings, data, model, training loop, curves, predictions on validation samples, reload of the last checkpoint.

- **Settings cell.** All the hyper-parameters are at the top. `CONFIG` gathers them, is given to the dataset, and is stored in the checkpoint: each key is commented.
- **`transform`** (in `CONFIG`): `None`, or a function `(x, y) -> (x, y)` applied by the dataset to every sample, e.g. for data augmentation.
- **`MODE`**: `"single"` (one interferogram), `"timeseries"` (the 10 dates of one location and baseline) or `"multibaseline"` (the 6/12/18-day interferograms of one date).
- **`VIS_SAMPLES`**: a fixed list of validation samples (location, baseline, date), so that the predictions of all your models are plotted on the same places. `dataset.locate(location, baseline, ref_date)` gives the index of a sample and `dataset.info(idx)` describes one.
- **Checkpoints**: `save_checkpoint` writes the model, the optimizer, the history and `CONFIG` after every epoch; `load_checkpoint` reloads them.

## General advice

- **Start small.** Run 1 or 2 epochs first to check that everything works (shapes, loss, plots), then launch the full training.
- **Check shapes.** Pass one batch through your model and print the shape after each step before training.
- **Compare fairly.** Keep the same protocol (epochs, learning rate, batch size, seed) between the runs you compare, and change one thing at a time.
- **Look at the right metrics.** Less than 10 % of the pixels move: the F1 score and the IoU are informative, the accuracy is not.
- **Variability.** Validation scores fluctuate from one epoch and one run to another: look at the curves, not at a single number, and repeat key experiments with 2 or 3 seeds if time allows.
- **Look at the predictions**, not only at the scores: where does the model fail (false alarms, missed areas, outlines)?
- **`NUM_WORKERS = 0`** is the safest choice in notebooks; increase it only if data loading is the bottleneck.

## Tracking experiments with Weights & Biases (optional)

[Weights & Biases](https://wandb.ai) records the curves, figures and configuration of every run in a web dashboard, where runs can be compared side by side. The notebooks log nothing by default.

**Setup (once per machine)**

1. Create a free account on https://wandb.ai (academic accounts are free).
2. `pip install wandb` (already in `requirements.txt`).
3. In a terminal: `wandb login`, then paste the API key given at https://wandb.ai/authorize. **Never write the key in a notebook.**

**In a notebook**, set `verboseWandb = True` (and optionally `WANDB_PROJECT`) in the settings cell. At each run:

- `init_wandb` starts a run named `<model>_<mode>` and stores `CONFIG`;
- `log_epoch` logs the training and validation losses and metrics after each epoch (`train/loss`, `val/f1`, ...);
- `log_figure` logs the curves and the predictions, and `finish_wandb` closes the run.

With `verboseWandb = False` these functions do nothing. The same calls work in your own training loop:

```python
from src.training import init_wandb, log_epoch, log_figure, finish_wandb

run = init_wandb(verboseWandb, WANDB_PROJECT, CONFIG, name="my_run")
for epoch in range(1, EPOCHS + 1):
    ...                                          # train and evaluate
    log_epoch(run, epoch, train_loss, train_metrics, val_loss, val_metrics)
fig = plot_predictions(model, val_loader.dataset, VIS_SAMPLES, device=DEVICE)
log_figure(run, "predictions", fig)
finish_wandb(run)                                # always close the run
```

**Tips**

- *Comparing methods*: keep all your runs in the same project, give explicit names (`name=...`), and group or filter them by `config.model` or `config.mode` in the dashboard.
- *Without internet* (e.g. on a cluster): launch Jupyter with `WANDB_MODE=offline`; runs are written in a `wandb/` folder and `wandb sync wandb/offline-run-*` uploads them later. `WANDB_MODE=disabled` turns wandb off without editing the notebooks.
- *Interrupted run*: if a training cell is stopped, the next `init_wandb` closes the previous run before starting a new one.
