"""AOC trainer shim adapting the vendored upstream training loop to the
contract that ``MSSAD.py`` expects (configurable train/test loss, unique
per-run checkpoint dir, 7-tuple return)."""

import os

import numpy as np
import torch

from AOC.trainer.early_stopping import EarlyStopping
from AOC.trainer.trainer import center_c, get_radius
from loss_function import make_loss
from models.anomaly_predict import ad_predict
from models.reasonable_metric import reasonable_accumulator, tsad_reasonable


def _score(data, output, hidden, center, length, loss_fn, config):
    loss_ae = loss_fn(output, data).mean(dim=2)
    loss_oc = (hidden - center.unsqueeze(0)) ** 2
    score = (
        config.omega1 * loss_ae.mean(dim=1)
        + config.omega2 * loss_oc.mean(dim=1)
    )
    if config.objective == 'soft-boundary':
        diff = score - length
        loss = length + (1.0 / config.nu) * torch.clamp_min(diff, 0).mean()
    else:
        loss = score.mean()
    return loss, score


def _run_epoch(model, loader, optimizer, center, length,
               loss_fn, config, device, epoch, train_mode):
    model.train(train_mode)
    targets, scores, losses = [], [], []
    grad_ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with grad_ctx:
        for batch in loader:
            data = batch[0].float().to(device).permute(0, 2, 1)
            target = batch[1].long().to(device)
            if train_mode:
                optimizer.zero_grad()
            output, hidden = model(data, training=train_mode)
            loss, score = _score(
                data, output, hidden, center, length, loss_fn, config)
            if train_mode:
                loss.backward()
                optimizer.step()
                if (config.objective == 'soft-boundary'
                        and epoch >= config.freeze_length_epoch):
                    length = torch.tensor(
                        get_radius(score, config.nu), device=device)
            losses.append(loss.item())
            targets.extend(target.reshape(-1).detach().cpu().numpy())
            scores.extend(score.detach().cpu().numpy())
    return np.array(targets), np.array(scores), float(np.mean(losses)), length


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
        os.path.join('.', 'best_network', config.dataset),
    )
    os.makedirs(save_dir, exist_ok=True)
    last_ckpt = os.path.join(
        save_dir,
        f'AOC_idx{idx:02d}_seed{seed}_{train_loss}_last.pth',
    )
    best_ckpt = os.path.join(save_dir, f'{idx:02d}_best_network.pth')
    early_stopping = EarlyStopping(save_dir, idx)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')

    center = torch.zeros(config.project_channels, device=device)
    center = center_c(train_dl, model, device, center, config,
                      eps=config.center_eps)
    length = torch.tensor(0, device=device)

    for epoch in range(1, config.num_epoch + 1):
        train_target, train_score, train_loss_val, length = _run_epoch(
            model, train_dl, optimizer, center, length,
            train_loss_fn, config, device, epoch, train_mode=True)
        val_target, val_score, val_loss_val, _ = _run_epoch(
            model, val_dl, optimizer, center, length,
            train_loss_fn, config, device, epoch, train_mode=False)

        if epoch < config.change_center_epoch:
            center = center_c(train_dl, model, device, center, config,
                              eps=config.center_eps)
        scheduler.step(train_loss_val)
        print(f'Epoch {epoch:3d} | '
              f'train_loss {train_loss_val:.4f} | '
              f'val_loss {val_loss_val:.4f}')

        if config.dataset == 'UCR':
            test_target, test_score, _, _ = _run_epoch(
                model, test_dl, optimizer, center, length,
                train_loss_fn, config, device, epoch, train_mode=False)
            test_aff, test_rpa, _, _, test_predict = ad_predict(
                test_target, test_score,
                config.threshold_determine, config.detect_nu)
            score_reasonable = tsad_reasonable(
                test_target, test_predict, config.time_step)
            early_stopping(score_reasonable, test_aff, test_rpa, model)
            if early_stopping.early_stop:
                print('Early stopping')
                break

    if config.dataset == 'UCR' and os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
    else:
        torch.save(model.state_dict(), last_ckpt)

    test_target, test_score, _, _ = _run_epoch(
        model, test_dl, optimizer, center, length,
        test_loss_fn, config, device, epoch=config.num_epoch,
        train_mode=False)

    # Free GPU memory before the CPU-bound ad_predict phase.
    try:
        model.to('cpu')
        optimizer.state.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    aff, rpa, pa, pw, predict = ad_predict(
        test_target, test_score,
        config.threshold_determine, config.detect_nu)

    if config.dataset == 'UCR':
        score_reasonable = tsad_reasonable(
            test_target, predict, config.time_step)
    else:
        score_reasonable = reasonable_accumulator()

    if train_loss != test_loss:
        print(f'[note] checkpoint selected under train_loss={train_loss!r}; '
              f'test scoring uses test_loss={test_loss!r}')

    return test_score, aff, rpa, pa, pw, score_reasonable, predict
