"""Multimodal ISSLIDE dataset: InSAR (as ISSLIDEDataset) + SPOT 6/7 2018 RGB image of the location.

  - "single"         : x_sar (3, 100, 100)     x_spot (3, 100, 100)   y (1, 100, 100)
  - "timeseries"     : x_sar (T, 3, 100, 100)  x_spot (3, 100, 100)   y (1, 100, 100)
  - "multibaseline"  : x_sar (B, 3, 100, 100)  x_spot (3, 100, 100)   y (1, 100, 100)
In the stacked modes, y is the union of the masks of the sequence (see ISSLIDEDataset).

One SPOT image per location, the same for every date of a sequence. x_spot is float32 in
[0, 1] and covers exactly the footprint of the SAR patch:
  - spot_resolution="sar" (default): on the SAR grid, (3, 100, 100); SAR pixel (i, j) gets
    the mean of the 10 x 7 SPOT pixels it covers;
  - spot_resolution="native": full resolution (~1.5 m), (3, 1000, 700).
"""
import os

import numpy as np
import tifffile
import torch

from .isslide_dataset import BASELINES, DEFAULT_ROOT, ISSLIDEDataset

SPOT_RESOLUTIONS = ("sar", "native")


class Multi_ISSLIDE(ISSLIDEDataset):
    def __init__(self, split, mode, root=DEFAULT_ROOT, baselines=BASELINES, transform=None, cache=True,
                 spot_resolution="sar"):
        """
        Same arguments as ISSLIDEDataset, except:
        transform       : optional callable (x_sar, x_spot, y) -> (x_sar, x_spot, y)
        spot_resolution : "sar" or "native"
        """
        if spot_resolution not in SPOT_RESOLUTIONS:
            raise ValueError(f"spot_resolution must be one of {SPOT_RESOLUTIONS}")
        super().__init__(split, mode, root=root, baselines=baselines, cache=cache)
        self.transform, self.spot_resolution = transform, spot_resolution

        # One SPOT crop per location, kept in memory if cache
        self.spot = {}
        if cache:
            for rows in self.items:
                self.spot[rows[0]["location"]] = self._load_spot(rows[0])

    def _load_spot(self, row):
        """SPOT crop of the location of row: from memory if cached, otherwise read from its file.
        float32 (3, H, W) on the SAR grid (H, W = self.size), or uint8 (3, 1000, 700) at native resolution."""
        if row["location"] in self.spot:
            return self.spot[row["location"]]
        spot = tifffile.imread(os.path.join(self.root, row["spot"])).transpose(2, 0, 1)    # (3, H, W) uint8
        if self.spot_resolution == "sar":
            h, w = self.size                                                                # SAR grid
            blocks = spot.reshape(3, h, spot.shape[1] // h, w, spot.shape[2] // w)
            spot = blocks.mean(axis=(2, 4), dtype=np.float32) / 255.0
        return torch.from_numpy(np.ascontiguousarray(spot))

    def __getitem__(self, idx):
        rows = self.items[idx]
        if self.mode == "single":
            x_sar, y = self._load(rows[0])                   # one interferogram: (3, H, W), (1, H, W)
            x_sar, y = x_sar.clone(), y.clone()              # copies: a transform cannot modify the cache
        else:
            xs, ys = [], []
            for row in rows:                                 # T dates or B baselines
                x, y = self._load(row)
                xs.append(x)
                ys.append(y)
            x_sar = torch.stack(xs)                          # (S, 3, H, W), new tensor
            y = torch.stack(ys).amax(dim=0)                  # (1, H, W): union of the S masks
        spot = self._load_spot(rows[0])
        x_spot = spot.float() / 255.0 if self.spot_resolution == "native" else spot.clone()

        if self.transform is not None:
            x_sar, x_spot, y = self.transform(x_sar, x_spot, y)
        return x_sar, x_spot, y
