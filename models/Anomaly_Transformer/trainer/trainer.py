"""Anomaly Transformer (AOT) trainer shim adapting the vendored upstream
training loop to the contract that ``MSSAD.py`` expects (configurable
train/test loss, unique per-run checkpoint dir, 7-tuple return). Reuses
the upstream minimax strategy by importing ``my_kl_loss`` /
``adjust_learning_rate`` directly."""

import os

import numpy as np
import torch

from Anomaly_Transformer.solver import adjust_learning_rate, my_kl_loss
from loss_function import make_loss
from models.anomaly_predict import ad_predict
from models.reasonable_metric import reasonable_accumulator, tsad_reasonable


_TEST_TEMPERATURE = 50.0


def _to_bsf(x_bfs, device):
    return x_bfs.float().to(device).transpose(1, 2).contiguous()


def _discrepancy_train(series, prior):
    sl_acc = pl_acc = 0.0
    n_layers = len(prior)
    for u in range(n_layers):
        p_norm = prior[u] / prior[u].sum(dim=-1, keepdim=True)
        sl_acc = sl_acc \
            + torch.mean(my_kl_loss(series[u], p_norm.detach())) \
            + torch.mean(my_kl_loss(p_norm.detach(), series[u]))
        pl_acc = pl_acc \
            + torch.mean(my_kl_loss(p_norm, series[u].detach())) \
            + torch.mean(my_kl_loss(series[u].detach(), p_norm))
    return sl_acc / n_layers, pl_acc / n_layers


def _discrepancy_per_step(series, prior, temperature):
    sl = pl = None
    for u in range(len(prior)):
        p_norm = prior[u] / prior[u].sum(dim=-1, keepdim=True)
        sl_u = my_kl_loss(series[u], p_norm.detach()) * temperature
        pl_u = my_kl_loss(p_norm, series[u].detach()) * temperature
        if sl is None:
            sl, pl = sl_u, pl_u
        else:
            sl = sl + sl_u
            pl = pl + pl_u
    return sl, pl


def Trainer(model, optimizer, train_dl, val_dl, test_dl,
            device, config, idx, seed,
            train_loss, test_loss,
            tre_lambda, sea_lambda, shap_lambda, mintrend):
    hp = dict(tre_lambda=tre_lambda, sea_lambda=sea_lambda,
              shap_lambda=shap_lambda, mintrend=mintrend)
    train_loss_fn = make_loss(train_loss, **hp)
    test_loss_fn = make_loss(test_loss, **hp)

    save_dir = getattr(
        config, 'model_save_dir',
        os.path.join('.', 'models', 'Anomaly_Transformer',
                     'model_states', config.dataset),
    )
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(
        save_dir,
        f'AOT_idx{idx:02d}_seed{seed}_{train_loss}.pth',
    )

    k = config.k
    base_lr = config.lr

    for epoch in range(1, config.num_epoch + 1):
        model.train()
        losses = []
        for batch in train_dl:
            x = _to_bsf(batch[0], device)
            out, series, prior, _ = model(x)
            rec = train_loss_fn(out, x).mean()
            sl, pl = _discrepancy_train(series, prior)
            loss1 = rec - k * sl
            loss2 = rec + k * pl
            optimizer.zero_grad()
            loss1.backward(retain_graph=True)
            loss2.backward()
            optimizer.step()
            losses.append(loss1.item())
        adjust_learning_rate(optimizer, epoch + 1, base_lr)
        print(f'Epoch {epoch:3d} | train_loss {float(np.mean(losses)):.4f}')

    torch.save(model.state_dict(), ckpt_path)

    model.eval()
    energies, labels = [], []
    with torch.no_grad():
        for batch in test_dl:
            x = _to_bsf(batch[0], device)
            label_bs = batch[1].cpu().numpy()
            out, series, prior, _ = model(x)
            per_step = test_loss_fn(out, x).mean(dim=-1)
            sl, pl = _discrepancy_per_step(series, prior, _TEST_TEMPERATURE)
            metric = torch.softmax(-sl - pl, dim=-1)
            cri = (metric * per_step).cpu().numpy()
            energies.append(cri.reshape(-1))
            labels.append(label_bs.reshape(-1))

    scores = np.concatenate(energies)
    targets = np.concatenate(labels)

    # Free GPU memory before the CPU-bound ad_predict phase.
    # optimizer.state.clear() drops Adam m/v (which model.to('cpu') doesn't move).
    try:
        model.to('cpu')
        optimizer.state.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    aff, rpa, pa, pw, predict = ad_predict(
        targets, scores,
        config.threshold_determine, config.detect_nu)

    if config.dataset == 'UCR':
        score_reasonable = tsad_reasonable(
            targets, predict, config.time_step)
    else:
        score_reasonable = reasonable_accumulator()

    if train_loss != test_loss:
        print(f'[note] checkpoint trained under train_loss={train_loss!r}; '
              f'test scoring uses test_loss={test_loss!r}')

    return scores, aff, rpa, pa, pw, score_reasonable, predict
