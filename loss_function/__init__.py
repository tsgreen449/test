"""Registry of reconstruction losses.

Each loss is a callable ``f(x_hat, x, **hparams) -> Tensor`` of shape
``(B, S, F)`` (no reduction); the trainer reduces."""

import torch.nn as nn

from .mssad_plus import mssad_plus


_mse_loss = nn.MSELoss(reduction='none')


def _mse(x_hat, x, **_):
    return _mse_loss(x_hat, x)


_REGISTRY = {
    'mse':        _mse,
    'mssad_plus': mssad_plus,
}

LOSS_NAMES = tuple(_REGISTRY)


def rec_error(name, x_hat, x, **hparams):
    try:
        fn = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f'Unknown loss name: {name!r}. Known: {LOSS_NAMES}'
        ) from None
    return fn(x_hat, x, **hparams)


def make_loss(name, **hparams):
    """Bind a loss name + hparams once, returning a ``f(x_hat, x)`` callable."""
    if name not in _REGISTRY:
        raise ValueError(
            f'Unknown loss name: {name!r}. Known: {LOSS_NAMES}'
        )
    fn = _REGISTRY[name]

    def _bound(x_hat, x):
        return fn(x_hat, x, **hparams)

    _bound.__name__ = f'{name}_bound'
    _bound.__qualname__ = _bound.__name__
    return _bound
