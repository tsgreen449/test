"""SensitiveHUE trainer shim adapting the vendored upstream Trainer to
the contract that ``MSSAD.py`` expects (configurable train/test loss,
unique per-run checkpoint dir, 7-tuple return)."""

import os
import numpy as np
import torch

from loss_function import make_loss
from models.anomaly_predict import ad_predict
from models.reasonable_metric import reasonable_accumulator, tsad_reasonable
from SensitiveHUE.sensitive_hue.trainer import Trainer as _UpstreamTrainer


class _StrADTrainer(_UpstreamTrainer):
    """Subclass of the upstream Trainer routing the per-element error
    through a callable resolved from ``loss_function`` (one for training,
    one for test scoring)."""

    def __init__(self, *args, train_loss='mse', test_loss='mse',
                 tre_lambda=1.0, sea_lambda=1.0,
                 shap_lambda=1.0, mintrend=1e-7, **kwargs):
        super().__init__(*args, **kwargs)
        hp = dict(tre_lambda=tre_lambda, sea_lambda=sea_lambda,
                  shap_lambda=shap_lambda, mintrend=mintrend)
        self._train_loss_fn = make_loss(train_loss, **hp)
        self._test_loss_fn = make_loss(test_loss, **hp)
        self._train_loss_name = train_loss
        self._test_loss_name = test_loss

    def loss_func(self, x_hat, x, log_var_recip, with_weight=True):
        rec_loss = self._train_loss_fn(x_hat, x)
        sigma_loss = rec_loss * log_var_recip.exp() - log_var_recip
        if with_weight:
            var = (-log_var_recip).exp().detach()
            mean_var = var.mean(dim=(0, 1)) ** self.alpha
            loss = (var * sigma_loss / mean_var).mean()
        else:
            loss = sigma_loss.mean()
        return rec_loss.mean(), loss

    @torch.no_grad()
    def _get_anomaly_score(self, data_loader, load_state=True, select_pos='mid'):
        assert select_pos in ('mid', 'tail')
        if load_state:
            self.model.load_state_dict(torch.load(self.model_save_path))
        self.model.eval()

        errors, labels = [], []
        for x, label in data_loader:
            x = x.type(torch.float32).to(self.device)
            rec, log_var_recip = self.model(x)

            anomaly_score = self._test_loss_fn(rec, x)
            if self._use_prob:
                anomaly_score = anomaly_score * log_var_recip.exp() - log_var_recip

            pos = x.size(1) // 2 if select_pos == 'mid' else x.size(1) - 1
            errors.append(anomaly_score[:, pos])
            labels.append(label[:, pos])

        errors = torch.cat(errors, dim=0).cpu().numpy()
        labels = torch.cat(labels, dim=0).cpu().numpy()

        return errors, labels


class _Bsf:
    """Loader adapter: yields ``(B, S, F)[, label]`` from MSSAD's
    ``(B, F, S)`` loader, broadcasting scalar labels to ``(B, S)``."""

    def __init__(self, loader, with_label):
        self._loader = loader
        self._with_label = with_label

    def __iter__(self):
        for batch in self._loader:
            x = batch[0].transpose(1, 2)
            if not self._with_label:
                yield x
            else:
                y = batch[1]
                if y.dim() == 1:
                    y = y.unsqueeze(1).expand(-1, x.size(1))
                yield x, y

    def __len__(self):
        return len(self._loader)


def Trainer(model, optimizer, train_dl, val_dl, test_dl,
            device, configs, idx, seed,
            train_loss, test_loss,
            tre_lambda, sea_lambda, shap_lambda, mintrend):
    save_dir = getattr(
        configs, 'model_save_dir',
        os.path.join('.', 'models', 'SensitiveHUE',
                     'model_states', configs.dataset),
    )
    trainer = _StrADTrainer(
        model=model,
        optimizer=optimizer,
        alpha=getattr(configs, 'alpha', 0.75),
        max_epoch=configs.num_epoch,
        model_save_dir=save_dir,
        use_prob=getattr(configs, 'use_prob', True),
        model_save_suffix=f'_{idx}_{seed}_{train_loss}',
        train_loss=train_loss, test_loss=test_loss,
        tre_lambda=tre_lambda, sea_lambda=sea_lambda,
        shap_lambda=shap_lambda, mintrend=mintrend,
    )

    trainer.train(_Bsf(train_dl, with_label=False),
                  _Bsf(val_dl, with_label=False))

    if train_loss != test_loss:
        print(f'[note] checkpoint selected under train_loss={train_loss!r}; '
              f'test scoring uses test_loss={test_loss!r}')

    select_pos = getattr(configs, 'select_pos', 'mid')
    errors, labels = trainer._get_anomaly_score(
        _Bsf(test_dl, with_label=True),
        load_state=True,
        select_pos=select_pos,
    )

    # Reduce per-feature errors to one score per window via median/IQR
    # normalisation + max (mirrors upstream get_pred_results).
    median = np.median(errors, axis=0)
    iqr_ = np.subtract(*np.percentile(errors, [75, 25], axis=0))
    errors = (errors - median) / (iqr_ + 1e-9)
    if getattr(configs, 'ignore_dims', None):
        errors[:, configs.ignore_dims] = 0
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
        labels, scores, configs.threshold_determine, configs.detect_nu)

    if configs.dataset == 'UCR':
        score_reasonable = tsad_reasonable(labels, predict, configs.time_step)
    else:
        score_reasonable = reasonable_accumulator()

    return scores, aff, rpa, pa, pw, score_reasonable, predict
