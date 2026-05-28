"""MSSAD variant with the trend-term log sign flipped to ``+log(diff)``,
so minimising the loss drives the trend difference toward zero. The
seasonality (FFT ``|.|_1``) and shape (``|.|_1``) terms match the
original MSSAD."""

import torch


def legendre_trend_projection(x):
    """First-order Legendre polynomial projection along ``dim=2``.

    :param x: ``(batch_size, feature, win_size)``
    :return: trend tensor of the same shape
    """
    batch_size, feature, win_size = x.shape

    t = torch.linspace(-1, 1, win_size, device=x.device).unsqueeze(0).unsqueeze(0)

    t_mean = t.mean(dim=2, keepdim=True)
    x_mean = x.mean(dim=2, keepdim=True)

    a1 = torch.sum((t - t_mean) * (x - x_mean), dim=2, keepdim=True) / torch.sum((t - t_mean) ** 2, dim=2, keepdim=True)
    a0 = x_mean - a1 * t_mean

    trend = a0 + a1 * t

    return trend


def _mssad_plus_bfs(outputs, targets, *,
                    tre_lambda, sea_lambda, shap_lambda, mintrend):
    """``(B, F, S)`` implementation; seasonality is averaged along time
    and broadcast back, matching the original MSSAD shape contract."""
    trend_out = legendre_trend_projection(outputs)
    trend_tar = legendre_trend_projection(targets)

    loss_tre = (trend_out - trend_tar).abs()
    loss_sea = (torch.fft.rfft(outputs, dim=2) - torch.fft.rfft(targets, dim=2)).abs()
    loss_sea = loss_sea.mean(dim=2, keepdim=True).expand_as(loss_tre)
    loss_shpe = (outputs - targets).abs()

    loss_tre = torch.clamp(loss_tre, min=mintrend)
    loss_tre = torch.log(loss_tre)

    return tre_lambda * loss_tre + sea_lambda * loss_sea + shap_lambda * loss_shpe


def mssad_plus(x_hat, x, *, tre_lambda, sea_lambda, shap_lambda, mintrend, **_):
    """``(B, S, F)`` wrapper around ``_mssad_plus_bfs``."""
    out = _mssad_plus_bfs(
        x_hat.transpose(1, 2).contiguous(),
        x.transpose(1, 2).contiguous(),
        tre_lambda=tre_lambda, sea_lambda=sea_lambda,
        shap_lambda=shap_lambda, mintrend=mintrend,
    )
    return out.transpose(1, 2).contiguous()
