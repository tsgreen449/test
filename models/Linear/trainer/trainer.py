"""LinearAE baseline trainer matching the contract that ``MSSAD.py``
expects. Plain reconstruction loop (no sigma loss, no one-class term),
with the per-element error coming from the central ``loss_function``
registry; test-time scoring mirrors the SHUE shim so RPA/PA/PW are
read from the same grid point as the SHUE backbone."""

import os

import numpy as np
import torch

from loss_function import make_loss
from models.anomaly_predict import ad_predict
from models.reasonable_metric import reasonable_accumulator, tsad_reasonable


def _to_bsf(batch_x):
    return batch_x.transpose(1, 2)


def _run_epoch(model, loader, optimizer, loss_fn, device, train_mode):
    model.train(train_mode)
    losses = []
    grad_ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with grad_ctx:
        for batch in loader:
            x = _to_bsf(batch[0]).float().to(device)
            if train_mode:
                optimizer.zero_grad()
            x_hat = model(x)
            loss = loss_fn(x_hat, x).mean()
            if train_mode:
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else float('nan')


@torch.no_grad()
def _score_windows(model, loader, loss_fn, device, select_pos):
    assert select_pos in ('mid', 'tail')
    model.eval()
    errors_pos, labels_pos = [], []
    for batch in loader:
        x = _to_bsf(batch[0]).float().to(device)
        y = batch[1]
        if y.dim() == 1:
            y = y.unsqueeze(1).expand(-1, x.size(1))
        x_hat = model(x)
        per_elem = loss_fn(x_hat, x)
        pos = x.size(1) // 2 if select_pos == 'mid' else x.size(1) - 1
        errors_pos.append(per_elem[:, pos])
        labels_pos.append(y[:, pos])
    errors_pos = torch.cat(errors_pos, dim=0).cpu().numpy()
    labels_pos = torch.cat(labels_pos, dim=0).cpu().numpy()
    return errors_pos, labels_pos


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
        os.path.join('.', 'models', 'Linear', 'model_states', config.dataset),
    )
    os.makedirs(save_dir, exist_ok=True)
    best_ckpt = os.path.join(
        save_dir,
        f'LIN_idx{idx:02d}_seed{seed}_{train_loss}_best.pth',
    )
    last_ckpt = os.path.join(
        save_dir,
        f'LIN_idx{idx:02d}_seed{seed}_{train_loss}_last.pth',
    )

    min_val_loss = float('inf')
    for epoch in range(1, config.num_epoch + 1):
        train_loss_val = _run_epoch(
            model, train_dl, optimizer, train_loss_fn,
            device, train_mode=True)
        val_loss_val = _run_epoch(
            model, val_dl, optimizer, train_loss_fn,
            device, train_mode=False)
        if val_loss_val < min_val_loss:
            min_val_loss = val_loss_val
            torch.save(model.state_dict(), best_ckpt)
        print(f'Epoch {epoch:3d} | '
              f'train_loss {train_loss_val:.6f} | '
              f'val_loss {val_loss_val:.6f}')

    torch.save(model.state_dict(), last_ckpt)

    if os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=device))

    if train_loss != test_loss:
        print(f'[note] checkpoint selected under train_loss={train_loss!r}; '
              f'test scoring uses test_loss={test_loss!r}')

    select_pos = getattr(config, 'select_pos', 'mid')
    errors, labels = _score_windows(
        model, test_dl, test_loss_fn, device, select_pos)

    # Reduce per-feature errors to one score per window via SHUE-style
    # median/IQR normalisation + max.
    median = np.median(errors, axis=0)
    iqr_ = np.subtract(*np.percentile(errors, [75, 25], axis=0))
    errors = (errors - median) / (iqr_ + 1e-9)
    if getattr(config, 'ignore_dims', None):
        errors[:, config.ignore_dims] = 0
    scores = errors.max(axis=1)

    # Free GPU memory before the CPU-bound ad_predict phase.
    try:
        model.to('cpu')
        optimizer.state.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    aff, rpa, pa, pw, predict = ad_predict(
        labels, scores, config.threshold_determine, config.detect_nu)

    if config.dataset == 'UCR':
        score_reasonable = tsad_reasonable(labels, predict, config.time_step)
    else:
        score_reasonable = reasonable_accumulator()

    return scores, aff, rpa, pa, pw, score_reasonable, predict
