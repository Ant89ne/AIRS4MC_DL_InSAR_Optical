"""Lightweight Temporal Attention Encoder (L-TAE) applied to every pixel of a feature-map sequence.

Simplified from U-TAE / L-TAE by Vivien Sainte Fare Garnot (github/VSainteuf), MIT License.
No temporal padding is handled: every sample of a batch has the same number of dates.
"""
import torch
import torch.nn as nn


class PositionalEncoder(nn.Module):
    """Sinusoidal encoding of the date positions, repeated for each attention head."""

    def __init__(self, d, T=1000, repeat=1):
        super().__init__()
        self.repeat = repeat
        self.register_buffer("denom", torch.pow(T, 2 * (torch.arange(d).float() // 2) / d))

    def forward(self, positions):                              # (N, T)
        table = positions[:, :, None] / self.denom[None, None]  # (N, T, d)
        table[:, :, 0::2] = torch.sin(table[:, :, 0::2])
        table[:, :, 1::2] = torch.cos(table[:, :, 1::2])
        return table.repeat(1, 1, self.repeat)                 # (N, T, d * repeat)


class LTAE2d(nn.Module):
    def __init__(self, in_channels=16, d_model=32, n_head=4, d_k=4, d_t=1,
                 mlp=None, dropout=0.2, T=1000, positional_encoding=True):
        """
        in_channels : channels of the input feature maps
        d_model     : channels after the input projection (must be divisible by n_head)
        n_head      : number of attention heads
        d_k         : dimension of keys / queries
        d_t         : number of learned queries = number of output maps per pixel
        mlp         : widths of the output MLP, default [d_model, in_channels]
        T           : period of the positional encoding
        """
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        mlp = mlp or [d_model, in_channels]
        assert mlp[0] == d_model
        self.n_head, self.d_k, self.d_t, self.d_model = n_head, d_k, d_t, d_model

        self.in_norm = nn.LayerNorm(in_channels)
        self.inconv = nn.Linear(in_channels, d_model)
        self.positional_encoder = (PositionalEncoder(d_model // n_head, T=T, repeat=n_head)
                                   if positional_encoding else None)

        # Learned queries (one set per head and per output map) and key projection
        self.Q = nn.Parameter(torch.randn(n_head, d_t, d_k) * (2.0 / d_k) ** 0.5)
        self.fc_k = nn.Linear(d_model, n_head * d_k)
        nn.init.normal_(self.fc_k.weight, mean=0, std=(2.0 / d_k) ** 0.5)
        self.attn_dropout = nn.Dropout(0.1)

        layers = []
        for i in range(len(mlp) - 1):
            layers.append(nn.Linear(mlp[i], mlp[i + 1]))
            layers.append(nn.BatchNorm1d(mlp[i + 1]))
        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(mlp[-1])
        self.out_channels = mlp[-1]

    def forward(self, x, positions):
        """
        x         : (N, T, C, H, W) feature maps
        positions : (N, T) temporal position of each date
        returns   : out (N, d_t, C_out, H, W), attention (n_head, N, d_t, T, H, W)
        """
        n, t, c, h, w = x.shape
        p = n * h * w

        # One sequence per pixel: (N*H*W, T, C)
        out = x.permute(0, 3, 4, 1, 2).reshape(p, t, c)
        out = self.inconv(self.in_norm(out))                                   # (P, T, d_model)
        if self.positional_encoder is not None:
            pos = positions[:, None, None, :].expand(n, h, w, t).reshape(p, t).float()
            out = out + self.positional_encoder(pos)

        # Multi-head attention with learned queries
        k = self.fc_k(out).view(p, t, self.n_head, self.d_k).permute(2, 0, 1, 3)  # (heads, P, T, d_k)
        v = out.view(p, t, self.n_head, -1).permute(2, 0, 1, 3)                   # (heads, P, T, d_model/heads)
        scores = torch.einsum("hqd,hptd->hpqt", self.Q, k) / self.d_k ** 0.5      # (heads, P, d_t, T)
        attn = self.attn_dropout(scores.softmax(dim=-1))
        out = torch.einsum("hpqt,hptd->hpqd", attn, v)                            # (heads, P, d_t, d_model/heads)

        # Concatenate heads, then MLP
        out = out.permute(1, 2, 0, 3).reshape(p * self.d_t, self.d_model)
        out = self.out_norm(self.dropout(self.mlp(out)))
        out = out.view(n, h, w, self.d_t, -1).permute(0, 3, 4, 1, 2)            # (N, d_t, C_out, H, W)

        attn = attn.view(self.n_head, n, h, w, self.d_t, t).permute(0, 1, 4, 5, 2, 3)
        return out, attn
