import torch

import os
import random
import secrets
import numpy as np
import pandas as pd
import json
from datetime import datetime
import argparse
from dataloader import *
from loss_function import LOSS_NAMES
from models.reasonable_metric import reasonable_accumulator
from ts_datasets.ts_datasets.anomaly import NAB, IOpsCompetition, SMAP, SMD, MSL, UCR
from tqdm import tqdm
from merlion.evaluate.anomaly import TSADScoreAccumulator as ScoreAcc, ScoreType
from utils import print_object
import matplotlib.pyplot as plt


# Args selections
start_time = datetime.now()
parser = argparse.ArgumentParser()

######################## Model parameters ########################
home_dir = os.getcwd()
parser.add_argument('--seed', default=6, type=int,
                    help='seed value')
parser.add_argument('--selected_dataset', default='ESA', type=str,
                    help='Dataset of choice: IOpsCompetition, UCR, SWaT, WADI, ESA, SMD, SMAP, MSL')
parser.add_argument('--selected_model', default='SHUE', type=str,
                    help='Model of choice: AOC, AOT, SHUE, LIN')
parser.add_argument('--train_loss', default='mssad', type=str, choices=LOSS_NAMES,
                    help=f'Train-time reconstruction loss; one of {LOSS_NAMES}')
parser.add_argument('--test_loss', default='mssad', type=str, choices=LOSS_NAMES,
                    help=f'Test-time anomaly score loss; one of {LOSS_NAMES}')
parser.add_argument('--tre_lambda', default=1.0, type=float,
                    help='Trend lambda')
parser.add_argument('--sea_lambda', default=1.0, type=float,
                    help='Seasonality lambda')
parser.add_argument('--shap_lambda', default=1.0, type=float,
                    help='Seasonality lambda')
parser.add_argument('--mintrend', default=1e-7, type=float,
                    help='Minimum trend value')
parser.add_argument('--device', default='cuda', type=str,
                    help='cpu or cuda')
parser.add_argument('--home_path', default=home_dir, type=str,
                    help='Project home directory')
args = parser.parse_args()

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(args.device)
data_type = args.selected_dataset
method = args.selected_model
selected_dataset = args.selected_dataset

if method == 'AOC':
    from models.AOC.trainer.trainer import Trainer
    from models.AOC.network.model import base_Model
elif method == 'AOT':
    from models.Anomaly_Transformer.trainer.trainer import Trainer
    from models.Anomaly_Transformer.model.AnomalyTransformer import AnomalyTransformer
elif method == 'SHUE':
    from models.SensitiveHUE.trainer.trainer import Trainer
    from models.SensitiveHUE.model.model import SensitiveHUE
elif method == 'LIN':
    from models.Linear.trainer.trainer import Trainer
    from models.Linear.network.model import LinearAE

exec(f'from conf.{method.lower()}.{data_type}_Configs import Config as Configs')
configs = Configs()

# ##### fix random seeds for reproducibility ########

train_loss = args.train_loss
test_loss = args.test_loss
SEED = args.seed
tre_lambda = args.tre_lambda
sea_lambda = args.sea_lambda
shap_lambda = args.shap_lambda
mintrend = args.mintrend

print(f'Dataset: {data_type}')
print(f'Method:  {method}')
print(f'Train loss: {train_loss}')
print(f'Test loss:  {test_loss}')

# Unique per-invocation output dir so parallel MSSAD.py runs never share
# log/checkpoint files. The trainer picks this up via configs.model_save_dir.
_run_id = secrets.token_hex(4)
_run_dir_name = (
    f"{method}_{train_loss}_{test_loss}_{SEED}_"
    f"{start_time:%Y%m%d_%H%M%S}_{_run_id}"
)
_METHOD_TO_SHIM_DIR = {
    'SHUE': 'SensitiveHUE',
    'AOC': 'AOC',
    'AOT': 'Anomaly_Transformer',
    'LIN': 'Linear',
}
_model_states_root = os.path.join(
    '.', 'models', _METHOD_TO_SHIM_DIR[method], 'model_states')
run_dir = os.path.join(_model_states_root, _run_dir_name)
if os.path.exists(run_dir):
    raise RuntimeError(
        f"Run output dir already exists: {run_dir}. Re-run to regenerate."
    )
os.makedirs(run_dir)
configs.model_save_dir = run_dir
# Mirror CLI loss-lambda args into configs so they show up in the serialised
# Hyper-parameter row of the per-run CSV.
configs.tre_lambda  = tre_lambda
configs.sea_lambda  = sea_lambda
configs.shap_lambda = shap_lambda
configs.mintrend    = mintrend
print(f'Run output dir: {run_dir}')

# Load datasets
if selected_dataset in ['SWaT', 'WADI', 'ESA']:
    model_num = 1
else:
    if selected_dataset == 'NAB':
        dt = NAB()
    elif selected_dataset == 'IOpsCompetition':
        dt = IOpsCompetition()
    elif selected_dataset == 'SMAP':
        dt = SMAP()
    elif selected_dataset == 'MSL':
        dt = MSL()
    elif selected_dataset == 'UCR':
        dt = UCR()
    else:
        dt = SMD()
    model_num = len(dt)



# Aggregate statistics from full dataset
all_test_rpa_score, all_test_pa_score, all_test_pw_score = [], [], []
all_anomaly_num, all_test_scores_reasonable = [], []
all_test_aff_score, all_test_aff_precision, all_test_aff_recall = [], [], []
detect_list = np.zeros(model_num)
for idx in tqdm(range(model_num)):

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(SEED)


    if selected_dataset == 'SWaT':
        train_data, test_data, train_labels, test_labels = swat()
    elif selected_dataset == 'WADI':
        train_data, test_data, train_labels, test_labels = wadi()
    elif selected_dataset == 'ESA':
        train_data, test_data, train_labels, test_labels = esa()
    else:
        time_series, meta_data = dt[idx]
        train_data, test_data, train_labels, test_labels = other_datasets(time_series, meta_data)

    print('>' * 32, len(train_data))
    print('>' * 32, len(test_data))

    print("Data loaded ...")
    if  method == 'AOT':
        train_dl, val_dl, test_dl, test_anomaly_window_num = data_generator2(train_data, test_data, train_labels, test_labels, SEED, configs)
    else:
        train_dl, val_dl, test_dl, test_anomaly_window_num = data_generator1(train_data, test_data, train_labels, test_labels, SEED, configs)

    # Load Model

    if  method == 'AOT':
        model = AnomalyTransformer(win_size=configs.window_size, enc_in=configs.input_c, c_out=configs.output_c, e_layers=3).to(device)
    elif method == 'SHUE':
        model = SensitiveHUE(step_num_in=configs.window_size, f_in=configs.input_c, dim_model=configs.dim_model, head_num=configs.head_num, 
                            dim_hidden_fc=configs.dim_hidden_fc, encode_layer_num=configs.encode_layer_num, dropout=configs.dropout).to(device)
    elif method == 'LIN':
        model = LinearAE(window_size=configs.window_size,
                         num_features=configs.input_c,
                         bottleneck_ratio=getattr(configs, 'bottleneck_ratio', 0.1),
                         bottleneck_k_min=getattr(configs, 'bottleneck_k_min', 8)).to(device)
    else:
        model = base_Model(configs, device).to(device)
    weight_decay = configs.weight
    model_optimizer = torch.optim.Adam(model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2),
                                    weight_decay=weight_decay)
    # Trainer
    test_score_origin, test_aff, test_rpa_score, test_pa_score, test_pw_score, score_reasonable, predict = Trainer(model, model_optimizer, train_dl,
                                                                            val_dl, test_dl, device, configs, idx, SEED,
                                                                            train_loss, test_loss,
                                                                            tre_lambda, sea_lambda, shap_lambda, mintrend)
    all_anomaly_num.append(test_anomaly_window_num)
    all_test_scores_reasonable.append(score_reasonable)
    all_test_aff_precision.append(test_aff["precision"])
    all_test_aff_recall.append(test_aff["recall"])
    all_test_aff_score.append(test_aff)
    all_test_rpa_score.append(test_rpa_score)
    all_test_pa_score.append(test_pa_score)
    all_test_pw_score.append(test_pw_score)

    

all_anomaly_num = np.array(all_anomaly_num)
sum_anomaly_num = np.sum(all_anomaly_num)
all_test_aff_precision = np.array(all_test_aff_precision)
all_test_aff_precision = all_test_aff_precision * all_anomaly_num / sum_anomaly_num
test_aff_precision = np.nansum(all_test_aff_precision)
all_test_aff_recall = np.array(all_test_aff_recall)
all_test_aff_recall = all_test_aff_recall * all_anomaly_num / sum_anomaly_num
test_aff_recall = np.nansum(all_test_aff_recall)
if test_aff_precision + test_aff_recall == 0:
    test_aff_f1 = 0
else:
    test_aff_f1 = 2 * (test_aff_precision * test_aff_recall) / (test_aff_precision + test_aff_recall)

total_test_rpa_score = sum(all_test_rpa_score, ScoreAcc())
total_test_pa_score = sum(all_test_pa_score, ScoreAcc())
total_test_pw_score = sum(all_test_pw_score, ScoreAcc())
total_test_scores_reasonable = sum(all_test_scores_reasonable, reasonable_accumulator())
# UCR is the only dataset that populates the reasonable accumulator;
# guard to avoid ZeroDivisionError elsewhere.
if configs.dataset == 'UCR':
    ucr_accuracy = total_test_scores_reasonable.get_all_metrics()
else:
    ucr_accuracy = {"accuracy": 0.0}

print('>' * 32)
if configs.dataset == 'UCR':
    print("UCR metrics:\n",
        f"accuracy: {ucr_accuracy}\n")
print("affiliation metrics:\n",
    f"Precision: {test_aff_precision:.5f}\n",
    f"Recall:    {test_aff_recall:.5f}\n"
    f"F1 Scores: {test_aff_f1:.5f}\n"
    "Revised-point-adjusted metrics:\n",
    f"Precision: {total_test_rpa_score.precision(ScoreType.RevisedPointAdjusted):.5f}\n",
    f"Recall:    {total_test_rpa_score.recall(ScoreType.RevisedPointAdjusted):.5f}\n"
    f"F1 score:  {total_test_rpa_score.f1(ScoreType.RevisedPointAdjusted):.5f}\n",
    "Point-adjusted metrics:\n",
    f"Precision: {total_test_pa_score.precision(ScoreType.PointAdjusted):.5f}\n",
    f"Recall:    {total_test_pa_score.recall(ScoreType.PointAdjusted):.5f}\n",
    f"F1 score:  {total_test_pa_score.f1(ScoreType.PointAdjusted):.5f}\n",
    "Point-wise metrics:\n",
    f"Precision: {total_test_pw_score.precision(ScoreType.Pointwise):.5f}\n",
    f"Recall:    {total_test_pw_score.recall(ScoreType.Pointwise):.5f}\n"
    f"F1 Scores:  {total_test_pw_score.f1(ScoreType.Pointwise):.5f}\n"
    "NAB Scores:\n",
    f"NAB Score (balanced):       {total_test_pa_score.nab_score():.5f}\n",
    f"NAB Score (high precision): {total_test_pa_score.nab_score(fp_weight=0.22):.5f}\n",
    f"NAB Score (high recall):    {total_test_pa_score.nab_score(fn_weight=2.0):.5f}\n"
    "seed:", SEED, "\n"
    "train loss:", train_loss, "\n"
    "test loss: ", test_loss, "\n"
    "tre_lambda:", tre_lambda, "\n"
    "sea_lambda:", sea_lambda, "\n"
    "shap_lambda:", shap_lambda, "\n"
    "config setup:\n"
    )
str_conf = print_object(configs)
if hasattr(configs, 'augmentation'):
    str_aug = print_object(configs.augmentation)
    str_conf += '\n' + str_aug

train_time = datetime.now()-start_time
print(f"Training time is : {train_time}")

path = "./results/"
if not os.path.exists(path):
    os.makedirs(path)

# Self-contained per-run CSV; parallel invocations get distinct filenames
# via the random suffix in _run_dir_name, so no cross-process locking is needed.
summary = os.path.join(path, f"{_run_dir_name}.csv")
df = pd.DataFrame()
model_name = _run_dir_name

# Pre-create as object dtype so mixed str/float/Timedelta assignments below
# work on pandas 2.x.
df[model_name] = pd.Series(dtype="object")

df.loc["Hyper-parameter", model_name] = str_conf
df.loc["Train Loss", model_name] = train_loss
df.loc["Test Loss", model_name] = test_loss
df.loc["trend lambda", model_name] = tre_lambda
df.loc["seasonality lambda", model_name] = sea_lambda
df.loc["shape lambda", model_name] = shap_lambda
df.loc["mintrend", model_name] = mintrend
df.loc["seed", model_name] = SEED
df.loc["Train Time", model_name] = train_time
df.loc["UCR Accuracy", model_name] = round(ucr_accuracy["accuracy"], 5)
df.loc["Affiliation Precision", model_name] = round(test_aff_precision, 5)
df.loc["Affiliation Recall", model_name] = round(test_aff_recall, 5)
df.loc["Affiliation F1", model_name] = round(test_aff_f1, 5)
df.loc["RPA Precision", model_name] = round(total_test_rpa_score.precision(ScoreType.RevisedPointAdjusted), 5)
df.loc["RPA Recall", model_name] = round(total_test_rpa_score.recall(ScoreType.RevisedPointAdjusted), 5)
df.loc["RPA F1", model_name] = round(total_test_rpa_score.f1(ScoreType.RevisedPointAdjusted), 5)
df.loc["PA Precision", model_name] = round(total_test_pa_score.precision(ScoreType.PointAdjusted), 5)
df.loc["PA Recall", model_name] = round(total_test_pa_score.recall(ScoreType.PointAdjusted), 5)
df.loc["PA F1", model_name] = round(total_test_pa_score.f1(ScoreType.PointAdjusted), 5)
df.loc["Point-wise Precision", model_name] = round(total_test_pw_score.precision(ScoreType.Pointwise), 5)
df.loc["Point-wise Recall", model_name] = round(total_test_pw_score.recall(ScoreType.Pointwise), 5)
df.loc["Point-wise F1", model_name] = round(total_test_pw_score.f1(ScoreType.Pointwise), 5)
df.loc["NAB Score (balanced)", model_name] = round(total_test_rpa_score.nab_score(), 5)
df.loc["NAB Score (high precision)", model_name] = round(total_test_rpa_score.nab_score(fp_weight=0.22), 5)
df.loc["NAB Score (high recall)", model_name] = round(total_test_rpa_score.nab_score(fn_weight=2.0), 5)

df.to_csv(summary, index=True)
print(f'Results saved to: {summary}')
