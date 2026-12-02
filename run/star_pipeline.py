import argparse
import os.path
import shutil
import time
import uuid

import pandas as pd
import torch
import yaml

from lib import util
from lib.metric import RepairEvaluator
from run.star_sample import Sample
from run.star_train import Train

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
    default='results_star.csv',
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
# Filter out some configs that dose not need to run
################################################################################

# Pre-filter invalid/duplicate configs so the progress counter is accurate
skip_counts = {}
filtered_configs = []
for exp_id_from_csv, cfg in configs_with_ids:
    cat_model = cfg['model']['training']['cat_model']
    cat_enc_mode = cfg['model']['training']['cat_enc_mode']
    cond_mode = cfg['model']['architecture']['cond_mode']
    attn_layers = cfg['model']['architecture']['attn_layers']

    if cat_model == 'multinomial' and cat_enc_mode != 'onehot':
        reason = f'cat_model={cat_model}, cat_enc_mode={cat_enc_mode}'
    elif (
        cond_mode
        in (
            'input',
            'input_t_adapn',
            'input_t_adapn_gate',
            'shared_input',
            'shared_input_t_adapn',
            'shared_input_t_adapn_gate',
            'shared_input_t_adapn_ft',
            'shared_input_t_adapn_gate_ft',
        )
        and attn_layers == 'multi'
    ):
        reason = f'cond_mode={cond_mode}, attn_layers=multi'
    elif exp_id_from_csv is None and cfg['exp']['skip_duplicate_experiments']:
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
    if exp_id_from_csv is not None:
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
    is_mix_data = config['data']['data_file']['is_mix_data']
    out_dir = os.path.join(out_base_path, data_name, 'cache', exp_id)
    repair_csv = os.path.join(out_dir, config['data']['data_file']['repair_file'])

    num_enc_mode = config['model']['training']['num_enc_mode']
    cat_enc_mode = config['model']['training']['cat_enc_mode']
    cat_model = config['model']['training']['cat_model']
    data_expansion = config['model']['training']['data_expansion']
    use_constraints = config['model']['training']['use_constraints']
    sample_mode = config['model']['training']['sample_mode']
    objective = config['model']['training']['objective']
    weighted_loss = config['model']['training']['weighted_loss']
    mask_nan_input = config['model']['training']['mask_nan_input']
    trn_step = config['model']['training']['trn_step']
    check_interval = config['model']['training']['check_interval']
    lr = config['model']['training']['lr']
    weight_decay = config['model']['training']['weight_decay']
    is_anneal_lr = config['model']['training']['is_anneal_lr']
    batch_size = config['model']['training']['batch_size']
    dropout = config['model']['training']['dropout']
    time_step = config['model']['training']['time_step']
    scheduler = config['model']['training']['scheduler']

    model_type = config['model']['type']
    cond_mode = config['model']['architecture']['cond_mode']
    n_layers = config['model']['architecture']['n_layers']
    d_model = config['model']['architecture']['d_model']
    init_weights = config['model']['architecture']['init_weights']
    l1_attn_weight = config['model']['architecture'].get('l1_attn_weight', 0.0)
    attn_layers = config['model']['architecture']['attn_layers']
    gumbel_temp = config['model']['architecture'].get('gumbel_temp', 1.0)

    track_pattern = config['exp']['track_pattern']
    preserve_info = config['exp']['preserve_info']
    comment = config['exp']['comment']

    device = config['environment']['device']
    # make the configured GPU the current device; otherwise device-implicit calls
    # (e.g. optimizer.step()'s graph-capture check, pin_memory) open a stray context on cuda:0
    if device.startswith('cuda'):
        torch.cuda.set_device(device)
    seed = config['environment']['seed']
    num_workers = config['environment']['num_workers']

    # Special attendance for some parameters
    # Assert that cond_mode is one of the valid values
    _valid_cond_modes = [
        'input',
        'input_t_adapn',
        'input_t_adapn_gate',
        'adapn',
        'adapn_gate',
        'shared_input',
        'shared_input_t_adapn',
        'shared_input_t_adapn_gate',
        'shared_adapn',
        'shared_adapn_gate',
        'shared_input_t_adapn_ft',
        'shared_input_t_adapn_gate_ft',
    ]
    assert cond_mode in _valid_cond_modes, f'Invalid cond_mode: {cond_mode}. Must be one of {_valid_cond_modes}'

    # Set is_res based on cond_mode
    if cond_mode in [
        'input_t_adapn_gate',
        'adapn_gate',
        'shared_input_t_adapn_gate',
        'shared_adapn_gate',
        'shared_input_t_adapn_gate_ft',
    ]:
        is_res = True
        print(f'Setting is_res=True for cond_mode={cond_mode}')
    else:
        is_res = False
        print(f'Setting is_res=False for cond_mode={cond_mode}')
    if attn_layers == 'single' or attn_layers is None:
        n_attn_layers = 1
    elif attn_layers == 'multi':
        n_attn_layers = n_layers

    if model_type == 'star':
        n_head = config['model']['architecture']['n_head']
    else:
        n_head = None

    # Skip training if sample_only is True
    if not sample_only:
        trn_begin_time = time.time()

        trn = Train(
            data_path=dirty_csv,
            is_mix_data=is_mix_data,
            out_dir=out_dir,
            trn_step=trn_step,
            check_interval=check_interval,
            lr=lr,
            weight_decay=weight_decay,
            is_anneal_lr=is_anneal_lr,
            batch_size=batch_size,
            num_enc_mode=num_enc_mode,
            cat_enc_mode=cat_enc_mode,
            cat_model=cat_model,
            data_expansion=data_expansion,
            use_constraints=use_constraints,
            sample_mode=sample_mode,
            objective=objective,
            weighted_loss=weighted_loss,
            mask_nan_input=mask_nan_input,
            model_type=model_type,
            cond_mode=cond_mode,
            d_model=d_model,
            n_layers=n_layers,
            is_res=is_res,
            n_head=n_head,
            init_weights=init_weights,
            n_attn_layers=n_attn_layers,
            l1_attn_weight=l1_attn_weight,
            dropout=dropout,
            time_step=time_step,
            scheduler=scheduler,
            device=device,
            seed=seed,
            num_workers=num_workers,
            track_pattern=track_pattern,
            gumbel_temp=gumbel_temp,
        )

        trn.do_train()

        trn_end_time = time.time()
    else:
        trn_begin_time = trn_end_time = 0

    # Extend the 'sampling' parameters to form combinations here.
    # This allows one training setting to coordinate with multiple sampling settings.
    config_sampling = util.generate_combinations(config)
    for config_s in config_sampling:
        sample_times = config_s['model']['sampling']['sample_times']
        sampling_steps = config_s['model']['sampling']['sampling_steps']
        is_ema_model = config_s['model']['sampling']['is_ema_model']
        sample_batch_size = config_s['model']['sampling']['sample_batch_size']

        sample_begin_time = time.time()

        sample = Sample(
            dirty_csv=dirty_csv,
            repaired_csv=repair_csv,
            is_mix_data=is_mix_data,
            out_dir=out_dir,
            batch_size=sample_batch_size,
            num_enc_mode=num_enc_mode,
            cat_enc_mode=cat_enc_mode,
            cat_model=cat_model,
            data_expansion=data_expansion,
            use_constraints=use_constraints,
            sample_mode=sample_mode,
            objective=objective,
            mask_nan_input=mask_nan_input,
            model_type=model_type,
            cond_mode=cond_mode,
            d_model=d_model,
            n_layers=n_layers,
            is_res=is_res,
            n_head=n_head,
            n_attn_layers=n_attn_layers,
            is_ema_model=is_ema_model,
            time_step=time_step,
            sampling_steps=sampling_steps,
            scheduler=scheduler,
            sample_times=sample_times,
            device=device,
            seed=seed,
            num_workers=num_workers,
            track_pattern=track_pattern,
            clean_csv=clean_csv,
            gumbel_temp=gumbel_temp,
        )

        sample.do_sample()

        sample_end_time = time.time()

        num_cols_names = sample.dataset.transformer.num_cols_names
        evaluator = RepairEvaluator.from_file_path(clean_csv, repair_csv, dirty_csv, num_cols_names)
        precision = evaluator.precision()
        recall = evaluator.recall()
        f1_score = evaluator.f1_score()
        num_nrmse = evaluator.num_nrmse()
        print(f'Precision: {precision}')
        print(f'Recall: {recall}')
        print(f'F1 Score: {f1_score}')
        print(f'NRMSE: {num_nrmse}')
        print(f'exp_id: {exp_id}')

        new_items_dict = {
            'exp_id': exp_id,
            'host_ip': host_ip,
            'recall': round(recall, 4),
            'precision': round(precision, 4),
            'f1_score': round(f1_score, 4),
            'num_nrmse': num_nrmse if num_nrmse != 'Not Defined' else (None, None),
            'trn_time': round(trn_end_time - trn_begin_time, 4),
            'smp_time': round(sample_end_time - sample_begin_time, 4),
            'comment': '',
        }
        params_dict = util.extract_lowest_dict(config_s)
        params_dict.update(new_items_dict)
        new_items_dict = params_dict

        # template:
        # new_items_dict['comment'] = f'entmax: {entmax_alpha} time_step: {time_step} trn_step: {trn_step}'

        combined_df = pd.DataFrame([new_items_dict])
        # put some cols in the front for convenience
        cols_front = [
            'exp_id',
            'name',
            'comment',
            'recall',
            'precision',
            'f1_score',
            'cond_mode',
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
