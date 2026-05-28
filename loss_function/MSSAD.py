import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


def legendre_trend_projection(x):
    """
    :param x: torch.Tensor, shape (batch_size, feature, win_size)
    :return: trend: torch.Tensor, shape (batch_size, feature, win_size)
    """
    batch_size, feature, win_size = x.shape

    t = torch.linspace(-1, 1, win_size, device=x.device).unsqueeze(0).unsqueeze(0)  

    t_mean = t.mean(dim=2, keepdim=True)  
    x_mean = x.mean(dim=2, keepdim=True)  

    a1 = torch.sum((t - t_mean) * (x - x_mean), dim=2, keepdim=True) / torch.sum((t - t_mean) ** 2, dim=2, keepdim=True)  
    a0 = x_mean - a1 * t_mean  

    trend = a0 + a1 * t 

    return trend


def MSSAD(outputs, targets, method='mean', tre_lambda=0.5, sea_lambda=0.5, shap_lambda=0.5, mintrend=1e-7):
    
    trend_out = legendre_trend_projection(outputs)
    trend_tar = legendre_trend_projection(targets)

    if method == 'mean':
        loss_tre = (trend_out - trend_tar).abs().mean()
        loss_sea = (torch.fft.rfft(outputs, dim=2) - torch.fft.rfft(targets, dim=2)).abs().mean()
        loss_shpe = (outputs - targets).abs().mean()
    else:
        loss_tre = (trend_out - trend_tar).abs()
        loss_sea = (torch.fft.rfft(outputs, dim=2) - torch.fft.rfft(targets, dim=2)).abs()
        loss_sea = loss_sea.mean(dim=2, keepdim=True)
        loss_sea = loss_sea.expand_as(loss_tre)

        loss_shpe = (outputs - targets).abs()
     
    loss_tre = torch.clamp(loss_tre, min=mintrend)
    loss_tre = - (torch.log(loss_tre))

    loss = tre_lambda * loss_tre + sea_lambda * loss_sea + shap_lambda * loss_shpe

    return loss


