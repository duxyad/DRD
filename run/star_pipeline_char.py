import argparse
import json
import math
import os.path
import shutil
import time
import uuid

import pandas as pd
import torch
import yaml

from lib import util
from lib.metric import RepairEvaluator
from run.star_sample_char import Sample
from run.star_train_char import Train

################################################################################
# Load basic parameters
################################################################################

parser = argparse.ArgumentParser()
parser.add_argument(
    '--config',
    type=str,
    help='Path to the config file, relative to the project root (always required)',
)
parser.add_argument(
    '--rec-file',
    type=str,
    help='Name of the csv file collecting the running parameters and final metrics',
    default='results_star_char.csv',
)

args = parser.parse_args()
config_file = args.config
rec_file = args.rec_file

# Validate arguments — all checks up front
if not config_file:
    parser.error('--config is always required')

################################################################################
# Get the run config needed.
################################################################################

config_path = util.get_absolute_path(config_file)

with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

# every value is a single one; this also turns strings YAML leaves unparsed (e.g. '1e-7') into numbers
configs = util.generate_combinations(config)
assert len(configs) == 1, f'every config value must be a single one, got {len(configs)} combinations'
config = configs[0]

host_ip = util.get_local_ip()
exp_id = util.get_curr_time_formatted() + '.' + str(uuid.uuid4())[:13]
data_name = config['name']
data_base_path = util.get_absolute_path(config['data_base_path'])
out_base_path = util.get_absolute_path(config['out_base_path'])
out_dir = os.path.join(out_base_path, data_name, exp_id)
clean_csv = os.path.join(data_base_path, data_name, config['clean_file'])
# optional json list of the numerical columns (e.g. num_cols.json); they are modeled as
# values instead of chars and get an NRMSE besides P / R / F1; null, or absent from the
# config, means none
num_cols_file = config.get('num_cols_file')
num_cols = None
if isinstance(num_cols_file, str) and num_cols_file:
    with open(os.path.join(data_base_path, data_name, num_cols_file), 'r') as f:
        num_cols = json.load(f)
dirty_csv = util.dirty_data(clean_csv, os.path.join(data_base_path, data_name, config['dirty_file']), data_name, out_dir, num_cols)
# one tokenizer per run, next to its checkpoints, so concurrent runs (e.g. a dirty
# and an oracle run on the same data) never overwrite each other's vocab; the char vocab
# is rebuilt from the training csv on every run and sampling loads it from there
tokenizer_path = os.path.join(out_dir, config.get('tokenizer_file', 'char_tokenizer.json'))
# record the parameters: a copy of the config file the run was started with
shutil.copy(config_path, os.path.join(out_dir, 'config.yaml'))

objective = config.get('objective', 'x0')  # 'x0', 'noise'
scheduler = config.get('scheduler', 'linear_var')  # 'linear', 'cosine', 'linear_var'
weighted_loss = config.get('weighted_loss', False)  # True, False
dyn_col_weight_alpha = config['dyn_col_weight_alpha']
dyn_col_weight_window = config['dyn_col_weight_window']
time_step = config['time_step']
trn_step = config['trn_step']
lr = config['lr']
batch_size = config['batch_size']
weight_decay = config.get('weight_decay', 0.0)
lr_plateau_factor = config.get('lr_plateau_factor', 0.5)
lr_plateau_window = config.get('lr_plateau_window', 100)
lr_plateau_patience = config.get('lr_plateau_patience', 5)
lr_plateau_threshold = config.get('lr_plateau_threshold', 0.10)
lr_plateau_cooldown = config.get('lr_plateau_cooldown', 0)
lr_plateau_min_lr_ratio = config.get('lr_plateau_min_lr_ratio', 0.05)
dropout = config.get('dropout', 0.0)
ema_rate = config.get('ema_rate', -1)
cond_drop_prob = config['cond_drop_prob']

d_model = config['d_model']
n_head = config['n_head']
char_n_layers = config.get('char_n_layers', 0)
noisy_n_layers = config['noisy_n_layers']
gumbel_temp = config.get('gumbel_temp', 2.0)
gate_init_logit = config.get('gate_init_logit', 5.0)
l1_attn_weight = config['l1_attn_weight']
mlm_mask_prob = config.get('mlm_mask_prob', 0.0)
mlm_loss_weight = config.get('mlm_loss_weight', 0.0)
attn_impl = config.get('attn_impl', 'flex')  # 'manual', 'sdpa', 'flex'

check_interval = config['check_interval']
comment = config['comment']

device = config['device']
# make the configured GPU the current device; otherwise device-implicit calls
# (e.g. optimizer.step()'s graph-capture check, pin_memory) open a stray context on cuda:0
if device.startswith('cuda'):
    torch.cuda.set_device(device)
seed = config['seed']
num_workers = config.get('num_workers', 8)
# 'none', 'default', 'reduce-overhead', 'max-autotune'
compile_mode = 'reduce-overhead'

sampling_steps = config['sampling_steps']
guidance_scale = config['guidance_scale']
n_samples = config['n_samples']
is_ema_model = config.get('is_ema_model', False)
sample_batch_size = config['sample_batch_size']
vote_threshold = config['vote_threshold']

# fail before training rather than at sampling: ema_rate <= 0 saves no EMA checkpoints
if ema_rate <= 0 and is_ema_model:
    raise ValueError(f'is_ema_model=True requires ema_rate > 0 (got ema_rate={ema_rate})')
# likewise, guidance needs the null condition that only cond_drop_prob > 0 trains
if cond_drop_prob <= 0 and guidance_scale != 1:
    raise ValueError(f'guidance_scale != 1 requires cond_drop_prob > 0 (got cond_drop_prob={cond_drop_prob})')
if not 1 <= vote_threshold <= n_samples:
    raise ValueError(f'vote_threshold must be in [1, n_samples={n_samples}] (got {vote_threshold})')

trn_begin_time = time.time()

trn = Train(
    data_path=dirty_csv,
    # data_path=clean_csv, # for oracle test
    tokenizer_path=tokenizer_path,
    out_dir=out_dir,
    trn_step=trn_step,
    check_interval=check_interval,
    lr=lr,
    weight_decay=weight_decay,
    lr_plateau_factor=lr_plateau_factor,
    lr_plateau_window=lr_plateau_window,
    lr_plateau_patience=lr_plateau_patience,
    lr_plateau_threshold=lr_plateau_threshold,
    lr_plateau_cooldown=lr_plateau_cooldown,
    lr_plateau_min_lr_ratio=lr_plateau_min_lr_ratio,
    batch_size=batch_size,
    objective=objective,
    scheduler=scheduler,
    time_step=time_step,
    weighted_loss=weighted_loss,
    dyn_col_weight_alpha=dyn_col_weight_alpha,
    dyn_col_weight_window=dyn_col_weight_window,
    d_model=d_model,
    n_head=n_head,
    char_n_layers=char_n_layers,
    noisy_n_layers=noisy_n_layers,
    dropout=dropout,
    gumbel_temp=gumbel_temp,
    gate_init_logit=gate_init_logit,
    l1_attn_weight=l1_attn_weight,
    mlm_mask_prob=mlm_mask_prob,
    mlm_loss_weight=mlm_loss_weight,
    cond_drop_prob=cond_drop_prob,
    attn_impl=attn_impl,
    compile_mode=compile_mode,
    ema_rate=ema_rate,
    device=device,
    seed=seed,
    num_workers=num_workers,
    num_cols=num_cols,
)

trn.do_train()

trn_end_time = time.time()
# only the final model is saved, and sampled
ckpt_step = trn.ckpt_step
trn_time = round(trn_end_time - trn_begin_time, 4)

exp_id_ckpt = f'{exp_id}.step{ckpt_step}'
repair_csv = os.path.join(out_dir, 'repaired.csv')

sample_begin_time = time.time()

sample = Sample(
    dirty_csv=dirty_csv,
    # dirty_csv=clean_csv, # for oracle test
    repaired_csv=repair_csv,
    tokenizer_path=tokenizer_path,
    out_dir=out_dir,
    batch_size=sample_batch_size,
    objective=objective,
    scheduler=scheduler,
    time_step=time_step,
    sampling_steps=sampling_steps,
    guidance_scale=guidance_scale,
    n_samples=n_samples,
    vote_threshold=vote_threshold,
    d_model=d_model,
    n_head=n_head,
    char_n_layers=char_n_layers,
    noisy_n_layers=noisy_n_layers,
    dropout=dropout,
    gumbel_temp=gumbel_temp,
    mlm_mask_prob=mlm_mask_prob,
    cond_drop_prob=cond_drop_prob,
    attn_impl=attn_impl,
    compile_mode=compile_mode,
    is_ema_model=is_ema_model,
    device=device,
    seed=seed,
    num_workers=num_workers,
    num_cols=num_cols,
)

# writes the repaired data to repair_csv
sample.do_sample()

sample_end_time = time.time()
evaluator = RepairEvaluator.from_file_path(clean_csv, repair_csv, dirty_csv, num_cols_names=num_cols)
precision = evaluator.precision()
recall = evaluator.recall()
f1_score = evaluator.f1_score()
# (all cells, cells differing from clean) NRMSE over the numerical columns
# clean up the run's dir, which is always kept, add others that need to be cleaned
os.remove(dirty_csv)
nrmse_all, nrmse_diff = evaluator.num_nrmse() or (math.nan, math.nan)
print(
    f'Precision: {precision}  Recall: {recall}  F1 Score: {f1_score}'
    + (f'  NRMSE: {nrmse_all} (diff {nrmse_diff})' if num_cols else '')
)

new_items_dict = {
    'exp_id': exp_id_ckpt,
    'host_ip': host_ip,
    'recall': round(recall, 4),
    'precision': round(precision, 4),
    'f1_score': round(f1_score, 4),
    'nrmse_all': round(nrmse_all, 4),
    'nrmse_diff': round(nrmse_diff, 4),
    'trn_step': ckpt_step,
    'trn_time': trn_time,
    'smp_time': round(sample_end_time - sample_begin_time, 4),
    'vote_threshold': vote_threshold,
}
record = util.extract_lowest_dict(config)
record.update(new_items_dict)
print(f'exp_id: {exp_id_ckpt}')
# the metrics go to out_dir/metric.json instead of the results csv;
# NaN (no numerical columns) is written as null
metric_keys = [
    'exp_id', 'recall', 'precision', 'f1_score', 'nrmse_all', 'nrmse_diff', 'trn_time', 'smp_time', 'comment',
]
metric = {k: None if isinstance(record[k], float) and math.isnan(record[k]) else record[k] for k in metric_keys}
with open(os.path.join(out_dir, 'metric.json'), 'w') as f:
    json.dump(metric, f, indent=2)
# combined_df = pd.DataFrame([record])
# # put some cols in the front for convenience
# cols_front = [
#     'exp_id',
#     'name',
#     'comment',
#     'recall',
#     'precision',
#     'f1_score',
#     'nrmse_all',
#     'nrmse_diff',
#     'trn_step',
#     'time_step',
# ]
# new_order = cols_front + [col for col in combined_df.columns if col not in cols_front]
# combined_df = combined_df[new_order]
# csv_file = os.path.join(out_base_path, data_name, f'{rec_file}')

# # in experiments, there are multiple processes that may access
# # the csv file the same time, and hence the lock here
# with util.file_lock(csv_file):
#     try:
#         # the parameters of the new record may be different
#         # with the existing one
#         existing_df = pd.read_csv(csv_file)

#         # Get columns from both DataFrames
#         cols1 = existing_df.columns.tolist()
#         cols2 = combined_df.columns.tolist()
#         # Combine the columns while preserving order
#         all_columns = (
#             cols_front
#             + [col for col in cols1 if col not in cols_front]
#             + [col for col in cols2 if col not in cols1 and col not in cols_front]
#         )
#         existing_df = existing_df.reindex(columns=all_columns)
#         combined_df = combined_df.reindex(columns=all_columns)

#         # Concatenate the existing data with the new data
#         final_df = pd.concat([combined_df, existing_df], ignore_index=True)
#         final_df.to_csv(csv_file, mode='w', header=True, index=False)
#     except FileNotFoundError:
#         # Apply column ordering for new files too
#         all_columns = cols_front + [col for col in combined_df.columns if col not in cols_front]
#         combined_df = combined_df.reindex(columns=all_columns)
#         combined_df.to_csv(csv_file, mode='w', header=True, index=False)

# the run's parameters are kept in out_dir/config.yaml instead (see above)
# combined_df.to_csv(os.path.join(out_dir, 'res_config_records.csv'))
