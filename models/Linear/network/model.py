"""Flatten-style linear autoencoder baseline backbone.

Two affine layers ``E(X) = W1 X + b1`` (encoder) and ``D(Z) = W2 Z + b2``
(decoder) with ``k < n``, applied to the flattened window
(``n = window_size * num_features``). The bottleneck ``k`` is computed
from ``bottleneck_ratio`` and ``bottleneck_k_min``, clamped to
``k <= n - 1``."""

import torch.nn as nn


class LinearAE(nn.Module):
    """Two-layer affine autoencoder on flattened ``(B, S, F)`` windows."""

    def __init__(self, window_size, num_features,
                 bottleneck_ratio=0.1, bottleneck_k_min=8):
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError(
                f'LinearAE: window_size and num_features must be positive, '
                f'got window_size={window_size}, num_features={num_features}'
            )
        n = int(window_size) * int(num_features)
        if n < 2:
            raise ValueError(
                f'LinearAE: flattened window size n=window_size*num_features '
                f'must be >= 2 to allow k < n with k >= 1, got n={n}'
            )
        k = max(int(bottleneck_k_min), int(round(float(bottleneck_ratio) * n)))
        if k >= n:
            k = n - 1

        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.flatten_dim = n
        self.bottleneck_dim = k

        self.encoder = nn.Linear(n, k, bias=True)
        self.decoder = nn.Linear(k, n, bias=True)

    def forward(self, x):
        b = x.shape[0]
        x_flat = x.reshape(b, self.flatten_dim)
        z = self.encoder(x_flat)
        x_hat_flat = self.decoder(z)
        x_hat = x_hat_flat.reshape(b, self.window_size, self.num_features)
        return x_hat

    def extra_repr(self):
        return (
            f'window_size={self.window_size}, '
            f'num_features={self.num_features}, '
            f'flatten_dim(n)={self.flatten_dim}, '
            f'bottleneck_dim(k)={self.bottleneck_dim}'
        )
