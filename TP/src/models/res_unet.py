"""Small residual UNet for binary segmentation of ISSLIDE patches.

Input : (N, in_channels, H, W), e.g. (N, 3, 100, 100) for cos/sin(phase) + coherence
Output: (N, out_channels, H, W) logits (apply sigmoid / BCEWithLogitsLoss)

Architecture (depth=3, base=16):
    encoder   ResBlock(in->16) | pool | ResBlock(16->32) | pool | ResBlock(32->64)  [bottleneck]
    decoder   up(64->32) + skip -> ResBlock(64->32) | up(32->16) + skip -> ResBlock(32->16)
    head      1x1 conv (16 -> out_channels)
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """conv3x3-BN-ReLU-conv3x3-BN + shortcut (conv1x1-BN), then ReLU."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.body(x) + self.shortcut(x))


class ResUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base=16, depth=3):
        """
        in_channels  : number of input channels (3 for one interferogram)
        out_channels : number of output maps (1 for binary move segmentation).
                       None removes the 1x1 head: the model then returns the
                       last decoder feature maps (base channels), e.g. to use it
                       as the spatial encoder of ResUTAE.
        base         : number of channels at the first level, doubled at each level
        depth        : number of resolution levels (depth-1 poolings)
        """
        super().__init__()
        chs = [base * 2 ** i for i in range(depth)]          # e.g. [16, 32, 64]

        self.encoders = nn.ModuleList()
        prev = in_channels
        for c in chs:
            self.encoders.append(ResBlock(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for c in reversed(chs[:-1]):                          # e.g. 32, 16
            self.ups.append(nn.ConvTranspose2d(prev, c, kernel_size=2, stride=2))
            self.decoders.append(ResBlock(2 * c, c))
            prev = c

        self.out_features = prev
        self.head = nn.Identity() if out_channels is None else nn.Conv2d(prev, out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            if i < len(self.encoders) - 1:
                skips.append(x)
                x = self.pool(x)

        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))

        return self.head(x)

