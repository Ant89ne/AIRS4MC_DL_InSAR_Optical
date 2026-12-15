"""ResUTAE: residual UNet + temporal attention, on the model of UTAE_post (APPALOOSA).

1. Spatial: the same ResUNet (without its 1x1 head) is applied to every date of the
   sequence, with shared weights -> one feature map per date, at full resolution.
2. Temporal: an L-TAE attends over the dates at each pixel and aggregates them into
   a single feature map (one learned query, d_t = 1).
3. Head: 1x1 conv -> logits.

Input : x (N, T, C, H, W), e.g. (N, 10, 3, 100, 100) in "timeseries" mode
        or (N, 3, 3, 100, 100) in "multibaseline" mode
        positions (N, T), optional: defaults to the date index 0..T-1
Output: (N, out_channels, H, W) logits, one aggregated map per sequence.
        The target is the (N, 1, H, W) union of the masks of the sequence,
        given directly by the dataset.
"""
import torch
import torch.nn as nn

from .ltae import LTAE2d
from .res_unet import ResUNet


class ResUTAE(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base=16, depth=3,
                 d_model=32, n_head=4, d_k=4, T=1000):
        """
        in_channels, base, depth : parameters of the shared ResUNet (see ResUNet)
        out_channels             : number of output maps (1 for binary segmentation)
        d_model, n_head, d_k, T  : parameters of the L-TAE (see LTAE2d)
        """
        super().__init__()
        self.spatial = ResUNet(in_channels, out_channels=None, base=base, depth=depth)
        c = self.spatial.out_features
        self.temporal = LTAE2d(in_channels=c, d_model=d_model, n_head=n_head, d_k=d_k,
                               d_t=1, mlp=[d_model, c], T=T)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x, positions=None, return_att=False):
        n, t, c, h, w = x.shape
        if positions is None:
            positions = torch.arange(t, device=x.device).expand(n, t)

        feats = self.spatial(x.reshape(n * t, c, h, w))             # shared over dates
        feats = feats.view(n, t, -1, h, w)                           # (N, T, base, H, W)

        out, att = self.temporal(feats, positions)                   # (N, 1, base, H, W)
        out = self.head(out[:, 0])                                   # (N, out_channels, H, W)
        return (out, att) if return_att else out

