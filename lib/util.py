import fcntl
import itertools
import os
import random
import shutil
import socket
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytz
from pandas._libs.parsers import STR_NA_VALUES


def get_local_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(('8.8.8.8', 80))
        return s.getsockname()[0]


@contextmanager
def file_lock(file_path):
    """Context manager for file locking to handle concurrency."""
    lock_path = f'{file_path}.lock'

    # Create the lock file if it doesn't exist
    if not os.path.exists(lock_path):
        open(lock_path, 'w').close()

    lock_file = open(lock_path, 'r+')
    try:
        # Acquire an exclusive lock (blocking)
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        # Release the lock
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


def generate_combinations(d, exclude_keys=None):
    """
    Recursively generate all combinations of a dictionary where values are lists.

    Parameters:
    d (dict or list): The dictionary or list to process, or it will be a simple value,
        in which case, it will simply be returned in a list
    exclude_keys: the part of a dict indicated by these keys will not be processed

    Returns:
    list: A list of dictionaries representing all combinations.
    """
    if exclude_keys is None:
        exclude_keys = []
    else:
        assert isinstance(exclude_keys, (list, tuple))

    if isinstance(d, dict):
        # the parts whose keys are in the exlude_keys will not go through the recursive process.
        # Work on a copy so that the original data is not changed, which will be a problem if
        # I call the generate_combinations more than once with different exclude keys settings
        # in a same script
        d_copy = d.copy()
        tp_dict = {}
        for key in exclude_keys:
            if key in d_copy:
                tp_dict[key] = d_copy.pop(key)  # Now pop from the copy

        keys, values = zip(*d_copy.items())
        combinations = [
            {**dict(zip(keys, combination)), **tp_dict}
            for combination in itertools.product(*(generate_combinations(v, exclude_keys) for v in values))
        ]
        return combinations

    elif isinstance(d, list):
        # For a list, generate combinations and flatten the list
        all_combinations = []
        for item in d:
            item_combinations = generate_combinations(item, exclude_keys)
            all_combinations.extend(item_combinations)
        return all_combinations

    else:
        # Base case: return the value in a list if it's not a dict or list.
        # Coerce strings that YAML left unparsed (e.g. '1e-6') to int/float.
        if isinstance(d, str):
            try:
                d = int(d)
            except ValueError:
                try:
                    d = float(d)
                except ValueError:
                    pass
        return [d]


def extract_lowest_dict(d):
    """
    Flatten a nested dictionary by extracting only the lowest level key-value pairs.

    Parameters:
    d (dict): The dictionary to flatten.

    Returns:
    dict: A flat dictionary containing only the lowest level key-value pairs.
    """
    flat_dict = {}

    def _extract(d):
        for k, v in d.items():
            if isinstance(v, dict):
                _extract(v)  # Recursively extract from sub-dictionary
            else:
                flat_dict[k] = v  # Store the key-value pair if not a dictionary

    _extract(d)
    return flat_dict


def get_project_root():
    # Get the directory of the current script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Traverse up the directory tree to find the root (assuming root contains 'my_project' as a unique identifier)
    while not os.path.isfile(os.path.join(current_dir, 'my_project_marker.txt')):
        parent_dir = os.path.dirname(current_dir)
        if parent_dir == current_dir:  # Root directory reached
            raise FileNotFoundError('Project root marker file not found.')
        current_dir = parent_dir

    return current_dir


def get_project_root():
    return str(Path(__file__).parent.parent)


def get_absolute_path(relative_path):
    return os.path.join(get_project_root(), relative_path)


def get_curr_time_formatted():
    china_timezone = pytz.timezone('Asia/Shanghai')
    china_time = datetime.now(china_timezone)
    return china_time.strftime('%Y%m%d.%H%M%S')


def _coerce_csv_row(row_data):
    """Convert a pandas Series or dict to a plain Python dict with native types."""
    import numpy as np
    import pandas as pd

    if hasattr(row_data, 'keys'):  # pandas Series or dict-like
        processed_row = {}
        for key in row_data.keys():
            value = row_data[key]
            if pd.isna(value):
                processed_row[key] = None
            elif isinstance(value, (np.int64, np.int32, np.int16, np.int8)):
                processed_row[key] = int(value)
            elif isinstance(value, (np.float64, np.float32, np.float16)):
                processed_row[key] = float(value)
            elif isinstance(value, np.bool_):
                processed_row[key] = bool(value)
            else:
                if isinstance(value, str):
                    try:
                        processed_row[key] = int(value)
                    except ValueError:
                        try:
                            processed_row[key] = float(value)
                        except ValueError:
                            processed_row[key] = value
                else:
                    processed_row[key] = value
        return processed_row
    return row_data


def create_config_yaml_from_csv_row_dynamic(row_data, output_path, template_config_path, preserve_keys=None):
    """
    Create a YAML config file from CSV row data based on template config structure.

    Parameters:
    row_data (dict or pandas.Series): Dictionary or pandas Series containing the parameter values from CSV
    output_path (str): Path where the YAML config file should be created
    template_config_path (str): Path to template config file
    preserve_keys (list): List of keys to preserve template values for (defaults to ['preserve_info', 'track_pattern'])
    """
    import yaml

    processed_row = _coerce_csv_row(row_data)

    # Load template config to understand structure
    with open(template_config_path, 'r') as f:
        template_config = yaml.safe_load(f)

    # Create new config by replacing template values with CSV data where available
    config = _populate_config_recursively(template_config, processed_row, preserve_keys)

    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def create_config_dict_from_csv_row_dynamic(row_data, template_config, preserve_keys=None):
    """
    Like create_config_yaml_from_csv_row_dynamic but returns the config dict
    in memory instead of writing it to a file.

    Parameters:
    row_data (dict or pandas.Series): Dictionary or pandas Series containing the parameter values from CSV
    template_config (dict): Already-loaded template config dict
    preserve_keys (list): List of keys to preserve template values for
    """
    processed_row = _coerce_csv_row(row_data)
    return _populate_config_recursively(template_config, processed_row, preserve_keys)


def _populate_config_recursively(template, row_data, preserve_keys=None):
    """
    Recursively populate config based on template structure and CSV row data.

    Parameters:
    template: Template structure to populate
    row_data: CSV row data to use for population
    preserve_keys: List of keys to preserve template values for
    """
    if preserve_keys is None:
        preserve_keys = []
    if isinstance(template, dict):
        result = {}
        for key, value in template.items():
            # Check if this key matches a CSV column and is not in preserve_keys
            if key in row_data and key not in preserve_keys:
                if isinstance(value, list) and len(value) == 1:
                    result[key] = [row_data[key]]
                else:
                    result[key] = row_data[key]
            else:
                result[key] = _populate_config_recursively(value, row_data, preserve_keys)
        return result

    elif isinstance(template, list):
        if len(template) == 1:
            if isinstance(template[0], dict):
                # Handle list with single dict (like model structure)
                return [_populate_config_recursively(template[0], row_data, preserve_keys)]
            else:
                # Single value list - keep as is unless we find matching data
                return template
        else:
            # Handle list with multiple items
            return [_populate_config_recursively(item, row_data, preserve_keys) for item in template]

    else:
        # Primitive value - keep template value
        return template


def check_experiment_exists(config, csv_file_path):
    """
    Check if an experiment with the same parameters already exists in the CSV file.
    Uses all parameters from type, architecture, and training sections.
    """
    if not os.path.exists(csv_file_path):
        return False

    try:
        existing_df = pd.read_csv(csv_file_path)
        if existing_df.empty:
            return False

        params_dict = {'type': config['model']['type']}
        if 'architecture' in config['model']:
            params_dict.update(config['model']['architecture'])
        if 'training' in config['model']:
            params_dict.update(config['model']['training'])

        filters = []
        for field, value in params_dict.items():
            if field in existing_df.columns:
                if value is None or pd.isna(value):
                    filters.append(existing_df[field].isna())
                else:
                    filters.append(existing_df[field] == value)

        if not filters:
            return False

        combined_filter = filters[0]
        for f in filters[1:]:
            combined_filter = combined_filter & f

        return not existing_df[combined_filter].empty

    except Exception as e:
        print(f'Warning: Could not check existing experiments: {e}')
        return False


def find_exp_id_in_csv_files(exp_id, search_locations):
    """
    Search for exp_id across CSV files in specified locations.

    Parameters:
    exp_id (str): The experiment ID to search for
    search_locations (list): List of CSV file paths or directory paths to search in

    Returns:
    tuple: (row_data, csv_file_path) if found

    Raises:
    FileNotFoundError: If a specified CSV file does not exist
    ValueError: If exp_id is not found in any of the CSV files
    """
    import glob

    import pandas as pd

    csv_files = []

    # Collect CSV files from search locations
    for location in search_locations:
        abs_location = get_absolute_path(location)

        # Check if it's a file
        if os.path.isfile(abs_location):
            csv_files.append(abs_location)
        elif location.endswith('.csv'):
            # User specified a CSV file but it doesn't exist
            raise FileNotFoundError(f'CSV file not found: {location}')
        # Check if it's a directory
        elif os.path.isdir(abs_location):
            # Search recursively for results_star*.csv files
            csv_pattern = os.path.join(abs_location, '**/results_star*.csv')
            found_files = glob.glob(csv_pattern, recursive=True)
            csv_files.extend(found_files)
        else:
            # Location doesn't exist at all
            raise FileNotFoundError(f'Location not found: {location}')

    # Search for exp_id in collected CSV files
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            if 'exp_id' in df.columns:
                matching_rows = df[df['exp_id'] == exp_id]
                if not matching_rows.empty:
                    return matching_rows.iloc[0], csv_file
        except Exception as e:
            print(f'Warning: Could not read {csv_file}: {e}')
            continue

    # exp_id not found in any CSV file
    raise ValueError(f'exp_id "{exp_id}" not found in any CSV files. Searched locations: {search_locations}')


REGEN_SETTINGS = {
    'Inpatient': {
        'seed': 0,
        'type_ratios': {'MS': 0.10, 'WV': 0.80, 'WP': 0.05, 'WD': 0.05},
        'wv_op_weights': {'insert': 0.9, 'drop': 0.05, 'change': 0.05},
        'wv_end_probs': {'insert': 0.95, 'drop': 0.95, 'change': 0.0},
        'wv_change2_prob': 0.5,
        'wd_orig_col_pairs': True,
        'col_RM_ratio': {},
    },
    'Facilities': {
        'seed': 0,
        'type_ratios': {'MS': 0.10, 'WV': 0.80, 'WP': 0.05, 'WD': 0.05},
        'wv_op_weights': {'insert': 0.9, 'drop': 0.05, 'change': 0.05},
        'wv_end_probs': {'insert': 0.95, 'drop': 0.95, 'change': 0.0},
        'wv_change2_prob': 0.5,
        'wd_orig_col_pairs': True,
        'col_RM_ratio': {},
    },
    'Flights': {
        'seed': 0,
        'type_ratios': {'MS': 0.50, 'WV': 0.45, 'WP': 0.05, 'WD': 0.0},
        'wv_op_weights': {'insert': 0.9, 'drop': 0.05, 'change': 0.05},
        'wv_end_probs': {'insert': 0.95, 'drop': 0.95, 'change': 0.0},
        'wv_change2_prob': 0.5,
        'wd_orig_col_pairs': True,
        'col_RM_ratio': {},
    },
    'Beers': {
        'seed': 0,
        'type_ratios': {'MS': 0.05, 'WV': 0.95, 'WP': 0.0, 'WD': 0.0},
        'col_types': {'ounces': 'WV', 'abv': 'WV', 'city': 'WV', 'state': 'MS'},
        'wv_insert_nondigit_cols': ['ounces', 'abv'],
        'wv_op_weights': {'insert': 1.0, 'drop': 0.0, 'change': 0.0},
        'wv_end_probs': {'insert': 1.0, 'drop': 0.0, 'change': 0.0},
        'wv_change2_prob': 0.5,
        'wd_orig_col_pairs': True,
        'col_RM_ratio': {},
    },
    'Hospital': {
        'seed': 0,
        'type_ratios': {'MS': 0.0, 'WV': 1.0, 'WP': 0.0, 'WD': 0.0},
        'wv_op_weights': {'insert': 0.0, 'drop': 0.0, 'change': 1.0},
        'wv_end_probs': {'insert': 0.0, 'drop': 0.0, 'change': 0.0},
        'wv_change_n_probs': {1: 0.7, 2: 0.25, 3: 0.05},
        'wd_orig_col_pairs': True,
        'col_RM_ratio': {},
    },
    'Tax': {
        'seed': 0,
        'type_ratios': {'MS': 0.0, 'WV': 1.0, 'WP': 0.0, 'WD': 0.0},
        'wv_op_weights': {'insert': 1.0, 'drop': 0.0, 'change': 0.0},
        'wv_end_probs': {'insert': 0.99, 'drop': 0.0, 'change': 0.0},
        'wv_change_n_probs': {1: 0.9, 2: 0.05, 3: 0.05},
        'wd_orig_col_pairs': True,
        'col_RM_ratio': {'zip': 0.7, 'rate': 0.7},
    },
    'Food': {
        'error_rate': 0.05,
        'seed': 0,
        'type_ratios': {'MS': 0.10, 'WV': 0.80, 'WP': 0.05, 'WD': 0.05},
        'wv_op_weights': {'insert': 0.9, 'drop': 0.05, 'change': 0.05},
        'wv_end_probs': {'insert': 0.95, 'drop': 0.95, 'change': 0.0},
        'wv_change2_prob': 0.5,
        'wd_orig_col_pairs': False,
        'col_RM_ratio': {},
    },
}


def classify_errors(clean_df, dirty_df, error_cells):
    clean_domains = {c: set(clean_df[c].dropna()) for c in clean_df.columns}
    all_clean_values = set().union(*clean_domains.values())

    err_stack = error_cells.stack()
    err_cells_list = err_stack.index[err_stack.values].tolist()
    pair_to_cells = {}
    for j, c2 in err_cells_list:
        dv = dirty_df.at[j, c2]
        if pd.isna(dv):
            continue
        pair_to_cells.setdefault((clean_df.at[j, c2], dv), []).append((j, c2))

    type_rows = []
    for i, c in err_cells_list:
        dv = dirty_df.at[i, c]
        cv = clean_df.at[i, c]
        partner = ''
        domain_cols = ''
        if pd.isna(dv):
            etype = 'MS'
        else:
            partners = pair_to_cells.get((dv, cv), [])
            wp_partners = [(j, c2) for (j, c2) in partners if c2 == c]
            wd_partners = [(j, c2) for (j, c2) in partners if c2 != c]
            if dv not in clean_domains[c] or wd_partners:
                domain_cols = ','.join(c2 for c2 in clean_df.columns if c2 != c and dv in clean_domains[c2])
            if wp_partners:
                etype = 'WP-swap'
                partner = ','.join(f'{j}' for j, _ in wp_partners)
            elif wd_partners:
                same_row = [(j, c2) for (j, c2) in wd_partners if j == i]
                etype = 'WD-swap-same-row' if same_row else 'WD-swap-diff-row'
                partner = ','.join(f'{j}:{c2}' for j, c2 in (same_row or wd_partners))
            elif dv in clean_domains[c]:
                etype = 'WP-no-swap'
            elif dv in all_clean_values:
                etype = 'WD-no-swap'
            else:
                etype = 'WV'
        type_rows.append(
            {
                'row': i,
                'column': c,
                'dirty': dv,
                'clean': cv,
                'type': etype,
                'swap_partner': partner,
                'domain_cols': domain_cols,
            }
        )
    return pd.DataFrame(type_rows, columns=['row', 'column', 'dirty', 'clean', 'type', 'swap_partner', 'domain_cols'])


def _singular_lower(name):
    name = name.lower()
    if name.endswith('ies'):
        return name[:-3] + 'y'
    if name.endswith(('xes', 'ses', 'shes', 'ches', 'zes')):
        return name[:-2]
    if name.endswith('s') and not name.endswith('ss'):
        return name[:-1]
    return name


def dirty_data(clean_csv, dirty_csv, data_name, out_dir, num_cols=None):
    # helps the author study repairing patterns
    regen_settings = {_singular_lower(k): v for k, v in REGEN_SETTINGS.items()}
    settings = regen_settings.get(_singular_lower(data_name))
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, 'dirty.csv')
    if settings is None:
        # no regeneration: the run works on its own copy of the original dirty csv
        shutil.copy(dirty_csv, out_csv)
        return out_csv
    seed = settings['seed']
    type_ratios = settings['type_ratios']
    wv_op_weights = settings['wv_op_weights']
    wv_end_probs = settings['wv_end_probs']
    wd_orig_col_pairs = settings['wd_orig_col_pairs']
    error_rate = settings.get('error_rate')
    col_types = settings.get('col_types')
    wv_insert_nondigit_cols = settings.get('wv_insert_nondigit_cols', [])
    wv_change2_prob = settings.get('wv_change2_prob')
    wv_change_n_probs = settings.get('wv_change_n_probs')
    col_rm_ratio = settings.get('col_RM_ratio', {})
    assert error_rate is None or not wd_orig_col_pairs, 'wd_orig_col_pairs needs the WD errors of a dirty file'
    assert (wv_change2_prob is None) != (wv_change_n_probs is None), 'set one of wv_change2_prob / wv_change_n_probs'
    assert col_types is None or set(col_types.values()) <= {'MS', 'WV'}, col_types
    assert all(0 <= r <= 1 for r in col_rm_ratio.values()), col_rm_ratio
    assert col_types is None or set(col_rm_ratio) <= set(col_types), 'col_RM_ratio columns not in col_types'

    clean_df = pd.read_csv(clean_csv, dtype='str')
    dirty_raw = clean_df.copy() if error_rate is not None else pd.read_csv(dirty_csv, dtype='str')
    assert dirty_raw.shape == clean_df.shape, f'dirty shape {dirty_raw.shape} != clean shape {clean_df.shape}'
    dirty_df = dirty_raw.copy()
    dirty_df.index = clean_df.index
    dirty_df.columns = clean_df.columns
    num_col_mask = pd.DataFrame(False, index=clean_df.index, columns=clean_df.columns)
    num_col_mask.loc[:, clean_df.columns.isin(num_cols or [])] = True
    if error_rate is not None:
        nonempty = (clean_df.notna() & ~num_col_mask).stack()
        picked = nonempty[nonempty].sample(n=round(error_rate * nonempty.sum()), random_state=seed).index
        error_cells = pd.DataFrame(False, index=clean_df.index, columns=clean_df.columns)
        for i, c in picked:
            error_cells.at[i, c] = True
    else:
        error_cells = (dirty_df != clean_df) & ~clean_df.isna()
    kept_cells = (clean_df.isna() & dirty_df.notna()) | num_col_mask

    if error_rate is not None:
        err_stack = error_cells.stack()
        error_type_df = pd.DataFrame(
            [
                {
                    'row': i,
                    'column': c,
                    'dirty': clean_df.at[i, c],
                    'clean': clean_df.at[i, c],
                    'type': 'none',
                    'swap_partner': '',
                    'domain_cols': '',
                }
                for i, c in err_stack.index[err_stack.values]
            ],
            columns=['row', 'column', 'dirty', 'clean', 'type', 'swap_partner', 'domain_cols'],
        )
    else:
        error_type_df = classify_errors(clean_df, dirty_df, error_cells)

    dirty_charset = sorted(set().union(*(set(v) for v in dirty_df.stack().dropna())))
    clean_domains = {c: set(clean_df[c].dropna()) for c in clean_df.columns}
    all_clean_values = set().union(*clean_domains.values())
    dirty_nondigit_charset = [ch for ch in dirty_charset if not ch.isdigit()]

    rng = random.Random(seed)
    max_tries = 1000

    def char_edit(value, col):
        insert_charset = dirty_nondigit_charset if col in wv_insert_nondigit_cols else dirty_charset
        ops = ['insert', 'drop', 'change'] if len(value) > 1 else ['insert', 'change']
        weights = [wv_op_weights[o] for o in ops]
        for _ in range(max_tries):
            o = rng.choices(ops, weights)[0]
            if o == 'insert':
                pos_kind = 'end' if rng.random() < wv_end_probs[o] else 'random'
                pos = len(value) if pos_kind == 'end' else rng.randint(0, len(value))
                new = value[:pos] + rng.choice(insert_charset) + value[pos:]
            elif o == 'drop':
                pos_kind = 'end' if rng.random() < wv_end_probs[o] else 'random'
                pos = len(value) - 1 if pos_kind == 'end' else rng.randrange(len(value))
                new = value[:pos] + value[pos + 1 :]
            else:
                pos_kind = 'end' if wv_end_probs[o] > 0 and rng.random() < wv_end_probs[o] else 'random'
                if wv_change_n_probs:
                    ns = [n for n in wv_change_n_probs if n <= len(value)]
                    n_chars = rng.choices(ns, [wv_change_n_probs[n] for n in ns])[0]
                else:
                    n_chars = 2 if len(value) > 1 and rng.random() < wv_change2_prob else 1
                chars = list(value)
                positions = (
                    range(len(value) - n_chars, len(value))
                    if pos_kind == 'end'
                    else rng.sample(range(len(value)), n_chars)
                )
                for pos in positions:
                    chars[pos] = rng.choice([ch for ch in dirty_charset if ch != value[pos]])
                new = ''.join(chars)
            if new != value and new.strip() != '' and new not in all_clean_values and new not in STR_NA_VALUES:
                return new
        raise RuntimeError(f'no WV edit found for {value!r} in {max_tries} tries')

    loc_df = error_type_df[['row', 'column', 'clean', 'dirty', 'type']].rename(columns={'type': 'orig_type'})
    if col_types:
        loc_df = loc_df[loc_df['column'].isin(col_types)]
    loc_df = loc_df[~loc_df['column'].isin(num_cols or [])]
    loc_df = loc_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    rm_mask = pd.Series(False, index=loc_df.index)
    for c, r in col_rm_ratio.items():
        assert c in clean_df.columns, c
        c_idx = loc_df.index[loc_df['column'] == c]
        rm_mask[c_idx[: round(r * len(c_idx))]] = True
    rm_df = loc_df[rm_mask]
    loc_df = loc_df[~rm_mask].reset_index(drop=True)
    n_errors = len(loc_df)
    rows, cols, cleans = loc_df['row'].tolist(), loc_df['column'].tolist(), loc_df['clean'].tolist()
    new_type = [''] * n_errors
    new_dirty = [None] * n_errors
    partner = [''] * n_errors
    if col_types:
        type_counts = {t: sum(col_types[c] == t for c in cols) for t in ['MS', 'WV', 'WP', 'WD']}
    else:
        type_counts = {
            'MS': round(type_ratios['MS'] * n_errors),
            'WP': 2 * round(type_ratios['WP'] * n_errors / 2),
            'WD': 2 * round(type_ratios['WD'] * n_errors / 2),
        }
        type_counts['WV'] = n_errors - sum(type_counts.values())

    def pair_up(etype, keys, valid):
        n_pairs = type_counts[etype] // 2
        groups = {}
        for k, g in enumerate(keys):
            groups.setdefault(g, []).append(k)
        first_free = dict.fromkeys(groups, 0)
        n_done = 0
        for k in range(n_errors):
            if n_done == n_pairs:
                break
            if new_type[k]:
                continue
            g = groups[keys[k]]
            f = first_free[keys[k]]
            while new_type[g[f]]:
                f += 1
            first_free[keys[k]] = f
            for k2 in (g[x] for x in range(f, len(g))):
                if k2 != k and not new_type[k2] and valid(k, k2):
                    for a, b in [(k, k2), (k2, k)]:
                        new_type[a] = etype
                        new_dirty[a] = cleans[b]
                        partner[a] = f'{rows[b]}:{cols[b]}'
                    n_done += 1
                    break
        if n_done < n_pairs:
            raise RuntimeError(f'only {n_done} of {n_pairs} {etype} swap pairs found')

    orig_wd_col_pairs = set()
    for r in error_type_df[error_type_df['type'].str.startswith('WD')].itertuples():
        others = (
            [p.split(':')[1] for p in r.swap_partner.split(',')]
            if r.type.startswith('WD-swap')
            else r.domain_cols.split(',')
        )
        orig_wd_col_pairs |= {frozenset((r.column, c2)) for c2 in others if c2}

    pair_up(
        'WD',
        rows,
        lambda a, b: cleans[a] != cleans[b]
        and cleans[b] not in clean_domains[cols[a]]
        and cleans[a] not in clean_domains[cols[b]]
        and (not wd_orig_col_pairs or frozenset((cols[a], cols[b])) in orig_wd_col_pairs),
    )
    pair_up('WP', cols, lambda a, b: cleans[a] != cleans[b])

    rest = [k for k in range(n_errors) if not new_type[k]]
    ms_cells = {k for k in rest if col_types[cols[k]] == 'MS'} if col_types else set(rest[: type_counts['MS']])
    for k in rest:
        if k in ms_cells:
            new_type[k], new_dirty[k] = 'MS', float('nan')
        else:
            new_type[k], new_dirty[k] = 'WV', char_edit(cleans[k], cols[k])

    loc_df = loc_df.assign(new_type=new_type, new_dirty=new_dirty, partner=partner)
    new_dirty_df = clean_df.mask(kept_cells, dirty_df)
    for i, c, new in zip(loc_df['row'], loc_df['column'], loc_df['new_dirty']):
        new_dirty_df.at[i, c] = new

    new_error_cells = error_cells & ~num_col_mask
    if col_types:
        new_error_cells.loc[:, ~new_error_cells.columns.isin(list(col_types))] = False
    for i, c in zip(rm_df['row'], rm_df['column']):
        new_error_cells.at[i, c] = False
    diff = (new_dirty_df != clean_df) & ~(new_dirty_df.isna() & clean_df.isna())
    orig_diff = (dirty_df != clean_df) & ~(dirty_df.isna() & clean_df.isna())
    assert (diff == (new_error_cells | (kept_cells & orig_diff))).all().all(), 'error locations changed'
    expected_type = {'MS': 'MS', 'WV': 'WV', 'WP': 'WP-swap', 'WD': 'WD-swap-same-row'}
    check_df = classify_errors(clean_df, new_dirty_df, new_error_cells).merge(
        loc_df[['row', 'column', 'new_type']], on=['row', 'column']
    )
    assert len(check_df) == n_errors
    assert (check_df['type'] == check_df['new_type'].map(expected_type)).all(), 'an error cell got another type'

    out_df = new_dirty_df.copy()
    out_df.columns = dirty_raw.columns
    out_df.to_csv(out_csv, index=False)
    reread = pd.read_csv(out_csv, dtype='str')
    reread.columns = clean_df.columns
    pd.testing.assert_frame_equal(reread, new_dirty_df)
    return out_csv


if __name__ == '__main__':
    # with open(get_absolute_path('run/config.yaml'), 'r') as file:
    #     config_cont = yaml.safe_load(file)
    # cfs = generate_combinations(config_cont)
    # for cf in cfs:
    #     break

    # Example usage
    formatted_time = get_curr_time_formatted()
    print(formatted_time)
