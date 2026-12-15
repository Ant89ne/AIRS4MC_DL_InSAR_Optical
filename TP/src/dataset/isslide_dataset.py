"""PyTorch dataset of the ISSLIDE subset (Data/ISSLIDE_subset).

Input channels: cos(phase), sin(phase), coherence. Train split = Vanoise, test split = Queyras.
  - "single"         : one interferogram          x (3, 100, 100)     y (1, 100, 100)
  - "timeseries"     : all dates of one location
                       and one baseline, by date   x (T, 3, 100, 100)  y (1, 100, 100)
  - "multibaseline"  : 6/12/18-day interferograms
                       of one reference date       x (B, 3, 100, 100)  y (1, 100, 100)
In the stacked modes, y is the union of the masks of the sequence: 1 where the pixel
moves in at least one of its interferograms.
cache=True (default): the whole split is loaded in memory at creation (~50 MB per split);
cache=False: every sample is read from the files when requested (for larger datasets).
"""
import os

import numpy as np
import pandas as pd
import tifffile
import torch
from torch.utils.data import Dataset

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "Data", "ISSLIDE_subset")
SPLITS = ("train", "test")
MODES = ("single", "timeseries", "multibaseline")
BASELINES = (6, 12, 18)
# Columns defining one sample in each mode
GROUP_BY = {
    "single": ["location", "baseline_days", "ref_date"],
    "timeseries": ["location", "baseline_days"],
    "multibaseline": ["location", "ref_date"],
}


class ISSLIDEDataset(Dataset):
    def __init__(self, split, mode, root=DEFAULT_ROOT, baselines=BASELINES, transform=None, cache=True):
        """
        split     : "train" (Vanoise) or "test" (Queyras)
        mode      : "single", "timeseries" or "multibaseline"
        baselines : temporal baselines (days) to keep, among 6, 12, 18
        transform : optional callable (x, y) -> (x, y)
        cache     : True = load the whole split in memory now, False = read each sample on request
        """
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not baselines or not set(baselines) <= set(BASELINES):
            raise ValueError(f"baselines must be a non-empty subset of {BASELINES}")
        self.root, self.split, self.mode, self.transform = root, split, mode, transform

        df = pd.read_csv(os.path.join(root, "samples.csv"))
        df = df[(df["split"] == split) & df["baseline_days"].isin(baselines)]
        # Sorted by date then baseline: every group below is then ordered by date
        # (timeseries) or by baseline (multibaseline)
        df = df.sort_values(["location", "ref_date", "baseline_days"])
        self.items = [group.to_dict("records") for _, group in df.groupby(GROUP_BY[mode], sort=True)]
        self.size = tifffile.imread(os.path.join(root, self.items[0][0]["phase"])).shape    # (H, W) of the SAR patches

        # Cache: phase file path -> (x, y) of every interferogram of the split
        self.memory = {}
        if cache:
            for row in df.to_dict("records"):
                self.memory[row["phase"]] = self._load(row)

    def __len__(self):
        return len(self.items)

    def _load(self, row):
        """Input x (3, H, W) and mask y (1, H, W) of one interferogram (one row of samples.csv):
        from memory if cached, otherwise read from its files."""
        if row["phase"] in self.memory:
            return self.memory[row["phase"]]
        phase = tifffile.imread(os.path.join(self.root, row["phase"])).astype(np.float32)
        coherence = tifffile.imread(os.path.join(self.root, row["coherence"])).astype(np.float32)
        mask = tifffile.imread(os.path.join(self.root, row["mask"])).astype(np.float32)
        x = torch.from_numpy(np.stack([np.cos(phase), np.sin(phase), coherence]))
        y = torch.from_numpy(mask[None])
        return x, y

    def __getitem__(self, idx):
        rows = self.items[idx]
        if self.mode == "single":
            x, y = self._load(rows[0])                       # one interferogram: (3, H, W), (1, H, W)
            x, y = x.clone(), y.clone()                      # copies: a transform cannot modify the cache
        else:
            xs, ys = [], []
            for row in rows:                                 # T dates or B baselines
                x, y = self._load(row)
                xs.append(x)
                ys.append(y)
            x = torch.stack(xs)                              # (S, 3, H, W), new tensor
            y = torch.stack(ys).amax(dim=0)                  # (1, H, W): union of the S masks
        if self.transform is not None:
            x, y = self.transform(x, y)
        return x, y

    def locate(self, location, baseline_days, ref_date):
        """Find the interferogram (location, baseline, reference date) in this dataset.

        Returns (idx, pos): idx is the sample containing it, pos its position in the
        stack (date index in "timeseries", baseline index in "multibaseline", 0 in "single").
        The same triplet therefore points to the same interferogram in every mode.
        """
        for idx, rows in enumerate(self.items):
            for pos, r in enumerate(rows):
                if (r["location"] == str(location) and int(r["baseline_days"]) == int(baseline_days)
                        and r["ref_date"] == ref_date):
                    return idx, pos
        raise KeyError(f"No sample {location} / {baseline_days} days / {ref_date} in this dataset.")

    def info(self, idx):
        """Metadata (park, location, baselines, dates) of sample idx."""
        rows = self.items[idx]
        return [{k: r[k] for k in ("park", "location", "baseline_days", "ref_date", "end_date")} for r in rows]
