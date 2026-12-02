import argparse
import os.path
import re
import shutil
import time
import uuid

import pandas as pd
import torch
import yaml

from lib import util
from lib.metric import RepairEvaluator
from run.star_sample_cell import Sample
from run.star_train_cell import Train

################################################################################
# Load basic parameters
################################################################################

parser = argparse.ArgumentParser()
parser.add_argument(
    '--config',
    type=str,
    help='Path to the config file (always required; used as main config or as template when --exp-csv is given)',
)
parser.add_argument(
    '--rec-file',
    type=str,
    help='Name of the csv file collecting the running parameters and final metrics',
    default='results_star_cell.csv',
)
parser.add_argument(
    '--exp-csv',
    type=str,
    help='Path to a CSV file of experiments to rerun. All rows will be run.',
)
parser.add_argument('--sample-only', action='store_true', help='Only run sampling (skip training), requires --exp-csv')

args = parser.parse_args()
config_file = args.config
rec_file = args.rec_file
exp_csv = args.exp_csv
sample_only = args.sample_only

# Validate arguments — all checks up front
if not config_file:
    parser.error('--config is always required (as main config or as template when --exp-csv is given)')
if sample_only and not exp_csv:
    parser.error('--sample-only requires --exp-csv')

################################################################################
# Get the run config needed.
################################################################################

template_config_path = util.get_absolute_path(os.path.join('configs', config_file))

with open(template_config_path, 'r') as file:
    template_config = yaml.safe_load(file)
# preserve_keys: taken from the template config instead of from the CSV row,
# allowing overrides when rerunning experiments via --exp-csv.
preserve_keys = template_config.get('exp', {}).pop('preserve_keys', [])

if exp_csv:
    exp_csv_path = util.get_absolute_path(exp_csv)
    all_rows_df = pd.read_csv(exp_csv_path)

    configs_with_ids = []
    for row in [all_rows_df.iloc[i] for i in range(len(all_rows_df))]:
        config_dict = util.create_config_dict_from_csv_row_dynamic(row, template_config, preserve_keys)
        for cfg in util.generate_combinations(config_dict, exclude_keys=['sampling']):
            configs_with_ids.append((row['exp_id'], cfg))
else:
    configs_with_ids = [(None, cfg) for cfg in util.generate_combinations(template_config, exclude_keys=['sampling'])]

################################################################################
# Filter out configs that are duplicates of an already-recorded experiment
################################################################################

skip_counts = {}
filtered_configs = []
for exp_id_from_csv, cfg in configs_with_ids:
    if exp_id_from_csv is None and cfg['exp']['skip_duplicate_experiments']:
        _out_base = util.get_absolute_path(cfg['data']['out_base_path'])
        _csv = os.path.join(_out_base, cfg['data']['name'], rec_file)
        with util.file_lock(_csv):
            if util.check_experiment_exists(cfg, _csv):
                reason = 'duplicate experiment'
            else:
                reason = None
    else:
        reason = None

    if reason:
        skip_counts[reason] = skip_counts.get(reason, 0) + 1
    else:
        filtered_configs.append((exp_id_from_csv, cfg))

if skip_counts:
    for reason, count in skip_counts.items():
        print(f'Pre-filter skip [{count}]: {reason}')
    print(f'Pre-filter total skipped: {sum(skip_counts.values())}')
configs = filtered_configs

################################################################################
################################################################################

n_total_configs = len(configs)
n_curr_configs = 0
host_ip = util.get_local_ip()
iter_start_time = time.time()

for exp_id_from_csv, config in configs:
    # show the progress
    elapsed = int(time.time() - iter_start_time)
    elapsed_str = f'{elapsed // 3600:02d}:{(elapsed % 3600) // 60:02d}:{elapsed % 60:02d}'
    print(f'{n_curr_configs + 1} / {n_total_configs} [{elapsed_str}]')

    # Use exp_id from CSV, from config, or generate a new one
    # A CSV exp_id ending in '.step<N>' (as recorded for a specific checkpoint) is split back
    # into the base exp_id (which addresses the training cache dir) and the requested checkpoint
    # step, so --sample-only reruns from such a row sample only that one checkpoint.
    requested_ckpt_step = None
    if exp_id_from_csv is not None:
        step_suffix_match = re.match(r'^(.*)\.step(\d+)$', exp_id_from_csv)
        if step_suffix_match:
            exp_id = step_suffix_match.group(1)
            requested_ckpt_step = int(step_suffix_match.group(2))
        else:
            exp_id = exp_id_from_csv
    elif config['exp'].get('exp_id'):
        exp_id = config['exp']['exp_id']
    else:
        exp_id = util.get_curr_time_formatted() + '.' + str(uuid.uuid4())[:13]

    data_name = config['data']['name']
    data_base_path = util.get_absolute_path(config['data']['data_base_path'])
    out_base_path = util.get_absolute_path(config['data']['out_base_path'])

    clean_csv = os.path.join(data_base_path, data_name, config['data']['data_file']['clean_file'])
    dirty_csv = os.path.join(data_base_path, data_name, config['data']['data_file']['dirty_file'])
    value_vocab_path = os.path.join(data_base_path, data_name, config['data']['value_vocab_file'])
    out_dir = os.path.join(out_base_path, data_name, 'cache', exp_id)
    repair_file_base, repair_file_ext = os.path.splitext(config['data']['data_file']['repair_file'])

    objective = config['model']['training']['objective']
    scheduler = config['model']['training']['scheduler']
    weighted_loss = config['model']['training']['weighted_loss']
    dyn_col_weight_alpha = config['model']['training']['dyn_col_weight_alpha']
    dyn_col_weight_window = config['model']['training']['dyn_col_weight_window']
    time_step = config['model']['training']['time_step']
    trn_step = config['model']['training']['trn_step']
    lr = config['model']['training']['lr']
    batch_size = config['model']['training']['batch_size']
    weight_decay = config['model']['training']['weight_decay']
    lr_plateau_factor = config['model']['training']['lr_plateau_factor']
    lr_plateau_window = config['model']['training']['lr_plateau_window']
    lr_plateau_patience = config['model']['training']['lr_plateau_patience']
    lr_plateau_threshold = config['model']['training']['lr_plateau_threshold']
    lr_plateau_cooldown = config['model']['training']['lr_plateau_cooldown']
    lr_plateau_min_lr_ratio = config['model']['training']['lr_plateau_min_lr_ratio']
    check_interval = config['model']['training']['check_interval']
    ckpt_interval = config['model']['training']['ckpt_interval']
    dropout = config['model']['training']['dropout']
    ema_rate = config['model']['training']['ema_rate']
    cond_drop_prob = config['model']['training']['cond_drop_prob']

    d_model = config['model']['architecture']['d_model']
    n_head = config['model']['architecture']['n_head']
    noisy_n_layers = config['model']['architecture']['noisy_n_layers']
    gumbel_temp = config['model']['architecture']['gumbel_temp']
    gate_init_logit = config['model']['architecture']['gate_init_logit']
    l1_attn_weight = config['model']['architecture']['l1_attn_weight']
    attn_impl = config['model']['architecture']['attn_impl']

    preserve_info = config['exp']['preserve_info']
    track_pattern = config['exp']['track_pattern']
    save_x0 = config['exp']['save_x0']
    comment = config['exp']['comment']

    device = config['environment']['device']
    # make the configured GPU the current device; otherwise device-implicit calls
    # (e.g. optimizer.step()'s graph-capture check, pin_memory) open a stray context on cuda:0
    if device.startswith('cuda'):
        torch.cuda.set_device(device)
    seed = config['environment']['seed']
    num_workers = config['environment']['num_workers']
    compile_mode = config['environment']['compile_mode']
    compute_dtype = config['environment']['compute_dtype']

    # Extend the 'sampling' parameters to form combinations here.
    # This allows one training setting to coordinate with multiple sampling settings.
    config_sampling = util.generate_combinations(config)
    # fail before training rather than at the first sampling: ema_rate <= 0 saves no EMA checkpoints
    # (sample-only reruns are left alone, as their checkpoints come from an earlier training run)
    if not sample_only and ema_rate <= 0 and any(c['model']['sampling']['is_ema_model'] for c in config_sampling):
        raise ValueError(f'is_ema_model=True requires ema_rate > 0 (got ema_rate={ema_rate})')
    # likewise, guidance needs the null condition that only cond_drop_prob > 0 trains
    if not sample_only and cond_drop_prob <= 0 and any(c['model']['sampling']['guidance_scale'] != 1 for c in config_sampling):
        raise ValueError(f'guidance_scale != 1 requires cond_drop_prob > 0 (got cond_drop_prob={cond_drop_prob})')

    # Skip training if sample_only is True
    if not sample_only:
        trn_begin_time = time.time()

        trn = Train(
            data_path=dirty_csv,
            value_vocab_path=value_vocab_path,
            out_dir=out_dir,
            trn_step=trn_step,
            check_interval=check_interval,
            ckpt_interval=ckpt_interval,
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
            noisy_n_layers=noisy_n_layers,
            dropout=dropout,
            gumbel_temp=gumbel_temp,
            gate_init_logit=gate_init_logit,
            l1_attn_weight=l1_attn_weight,
            cond_drop_prob=cond_drop_prob,
            attn_impl=attn_impl,
            compile_mode=compile_mode,
            compute_dtype=compute_dtype,
            track_pattern=track_pattern,
            ema_rate=ema_rate,
            device=device,
            seed=seed,
            num_workers=num_workers,
        )

        trn.do_train()

        trn_end_time = time.time()
        # (step, wall-clock time the checkpoint was written) pairs, oldest first
        checkpoints = trn.checkpoints
    else:
        trn_begin_time = trn_end_time = 0
        available_steps = Train.list_checkpoint_steps(out_dir)
        if requested_ckpt_step is not None:
            # exp_id from the CSV named one specific checkpoint (e.g. 'base.step1000') — sample only that one
            if requested_ckpt_step not in available_steps:
                raise FileNotFoundError(
                    f'Requested checkpoint step {requested_ckpt_step} not found in {out_dir} '
                    f'(available steps: {available_steps})'
                )
            checkpoints = [(requested_ckpt_step, 0)]
        else:
            # no specific checkpoint requested; sample from every checkpoint already in out_dir
            checkpoints = [(step, 0) for step in available_steps]

    # save_x0 only applies to the last checkpoint sampled (the final one after training), so the
    # mid-training checkpoints don't each write a full set of x0 shards
    final_ckpt_step = max(step for step, _ in checkpoints)

    for ckpt_step, ckpt_time in checkpoints:
        exp_id_ckpt = f'{exp_id}.step{ckpt_step}'
        repair_csv = os.path.join(out_dir, f'{repair_file_base}_step{ckpt_step}{repair_file_ext}')
        trn_time = round(ckpt_time - trn_begin_time, 4) if not sample_only else 0

        for config_s in config_sampling:
            sampling_steps = config_s['model']['sampling']['sampling_steps']
            corrupt_steps = config_s['model']['sampling']['corrupt_steps']
            guidance_scale = config_s['model']['sampling']['guidance_scale']
            n_samples = config_s['model']['sampling']['n_samples']
            is_ema_model = config_s['model']['sampling']['is_ema_model']
            sample_batch_size = config_s['model']['sampling']['sample_batch_size']

            sample_begin_time = time.time()

            sample = Sample(
                dirty_csv=dirty_csv,
                repaired_csv=repair_csv,
                value_vocab_path=value_vocab_path,
                out_dir=out_dir,
                batch_size=sample_batch_size,
                objective=objective,
                scheduler=scheduler,
                time_step=time_step,
                sampling_steps=sampling_steps,
                corrupt_steps=corrupt_steps,
                guidance_scale=guidance_scale,
                n_samples=n_samples,
                d_model=d_model,
                n_head=n_head,
                    noisy_n_layers=noisy_n_layers,
                dropout=dropout,
                gumbel_temp=gumbel_temp,
                cond_drop_prob=cond_drop_prob,
                attn_impl=attn_impl,
                compile_mode=compile_mode,
                compute_dtype=compute_dtype,
                is_ema_model=is_ema_model,
                ckpt_step=ckpt_step,
                save_x0=save_x0 and ckpt_step == final_ckpt_step,
                device=device,
                seed=seed,
                num_workers=num_workers,
            )

            sample.do_sample()

            sample_end_time = time.time()

            evaluator = RepairEvaluator.from_file_path(clean_csv, repair_csv, dirty_csv)
            precision = evaluator.precision()
            recall = evaluator.recall()
            f1_score = evaluator.f1_score()
            print(f'Precision: {precision}')
            print(f'Recall: {recall}')
            print(f'F1 Score: {f1_score}')
            print(f'exp_id: {exp_id_ckpt}')

            new_items_dict = {
                'exp_id': exp_id_ckpt,
                'host_ip': host_ip,
                'recall': round(recall, 4),
                'precision': round(precision, 4),
                'f1_score': round(f1_score, 4),
                'trn_step': ckpt_step,
                'trn_time': trn_time,
                'smp_time': round(sample_end_time - sample_begin_time, 4),
                'comment': comment,
            }
            params_dict = util.extract_lowest_dict(config_s)
            params_dict.update(new_items_dict)
            new_items_dict = params_dict

            combined_df = pd.DataFrame([new_items_dict])
            # put some cols in the front for convenience
            cols_front = [
                'exp_id',
                'name',
                'comment',
                'recall',
                'precision',
                'f1_score',
                'trn_step',
                'time_step',
            ]
            new_order = cols_front + [col for col in combined_df.columns if col not in cols_front]
            combined_df = combined_df[new_order]
            csv_file = os.path.join(out_base_path, data_name, f'{rec_file}')

            # in experiments, there are multiple processes that may access
            # the csv file the same time, and hence the lock here
            with util.file_lock(csv_file):
                try:
                    # the parameters of the new record may be different
                    # with the existing one
                    existing_df = pd.read_csv(csv_file)

                    # Get columns from both DataFrames
                    cols1 = existing_df.columns.tolist()
                    cols2 = combined_df.columns.tolist()
                    # Combine the columns while preserving order
                    all_columns = (
                        cols_front
                        + [col for col in cols1 if col not in cols_front]
                        + [col for col in cols2 if col not in cols1 and col not in cols_front]
                    )
                    existing_df = existing_df.reindex(columns=all_columns)
                    combined_df = combined_df.reindex(columns=all_columns)

                    # Concatenate the existing data with the new data
                    final_df = pd.concat([combined_df, existing_df], ignore_index=True)
                    final_df.to_csv(csv_file, mode='w', header=True, index=False)
                except FileNotFoundError:
                    # Apply column ordering for new files too
                    all_columns = cols_front + [col for col in combined_df.columns if col not in cols_front]
                    combined_df = combined_df.reindex(columns=all_columns)
                    combined_df.to_csv(csv_file, mode='w', header=True, index=False)

            # also save a copy of the records in the out dir for possible future analysis
            combined_df.to_csv(os.path.join(out_dir, 'res_config_records.csv'))

    # update the counter.
    n_curr_configs += 1

    # clean up the cache dir
    if not preserve_info:
        shutil.rmtree(out_dir)
