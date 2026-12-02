import json
import math
import os
import pickle
import re

import numpy as np
import pandas as pd
import torch
from scipy.spatial import distance
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader, Dataset

NUMERICAL_FLAG = 'number'
CATEGORICAL_FLAG = 'str'


def _get_metadata_file_path(dir_path, is_mix_data):
    """
    Helper function to get the correct metadata file path based on data type.

    Args:
        dir_path: Directory path where metadata file is located
        is_mix_data: Boolean flag indicating if data is mix type (True) or raw type (False)

    Returns:
        Full path to the metadata JSON file
    """
    metadata_filename = 'mix_data_cols_metadata.json' if is_mix_data else 'raw_data_cols_metadata.json'
    return os.path.join(dir_path, metadata_filename)


def load_and_calibrate_csv(csv_path, metadata_path, is_mix_data):
    """
    Load CSV file and calibrate column dtypes during read based on metadata.

    This function reads metadata to determine column types and loads the CSV with
    appropriate dtypes specified. Categorical columns are loaded as 'string', while
    numerical and NaN-only columns are loaded as float.

    Args:
        csv_path: Path to the CSV file to load
        metadata_path: Path to the metadata JSON file or directory containing it
        is_mix_data: Boolean flag indicating if data is mix type (True) or raw type (False)

    Returns:
        tuple: (calibrated_df, num_cols_names)
            - calibrated_df: pandas DataFrame with calibrated column types
            - num_cols_names: List of numerical column names, or None if no numerical columns

    Example:
        >>> df, num_cols = load_and_calibrate_csv('data.csv', 'metadata.json', True)
        >>> print(num_cols)  # ['age', 'salary']
    """
    # Read metadata file
    if os.path.isdir(metadata_path):
        metadata_file = _get_metadata_file_path(metadata_path, is_mix_data)
    else:
        metadata_file = metadata_path

    with open(metadata_file, 'r') as f:
        cols_metadata = json.load(f)

    # Build dtype dict for pandas read_csv
    # Categorical → 'string', Numerical/NaN → float
    cols_dtype = {col: 'string' if md['dtype'] == CATEGORICAL_FLAG else float for col, md in cols_metadata.items()}

    # Extract numerical column names (excluding NaN-only columns which have dtype=None)
    num_cols_names = [col for col, md in cols_metadata.items() if md['dtype'] == NUMERICAL_FLAG]

    # Convert empty list to None
    num_cols_names = None if len(num_cols_names) == 0 else num_cols_names

    # Load CSV with specified dtypes
    calibrated_df = pd.read_csv(csv_path, dtype=cols_dtype)

    return calibrated_df, num_cols_names


def validate_and_calibrate_dataframe(df, metadata_path, is_mix_data):
    """
    Validate and calibrate an existing DataFrame against metadata specifications.

    This function first checks if the DataFrame already matches specifications. If so,
    it returns it as-is. If not, it checks that all columns are string type (safe starting
    point), then converts dtypes according to metadata.

    Args:
        df: pandas DataFrame to validate and calibrate
        metadata_path: Path to the metadata JSON file or directory containing it
        is_mix_data: Boolean flag indicating if data is mix type (True) or raw type (False)

    Returns:
        tuple: (calibrated_df, num_cols_names)
            - calibrated_df: pandas DataFrame with calibrated column types
            - num_cols_names: List of numerical column names, or None if no numerical columns

    Raises:
        AssertionError: If a column marked as dtype=None is not all NaN
        ValueError: If DataFrame dtypes don't match and not all columns are string type

    Example:
        >>> df, num_cols = validate_and_calibrate_dataframe(df, 'metadata.json', True)
    """
    # Read metadata file
    if os.path.isdir(metadata_path):
        metadata_file = _get_metadata_file_path(metadata_path, is_mix_data)
    else:
        metadata_file = metadata_path

    with open(metadata_file, 'r') as f:
        cols_metadata = json.load(f)

    # Step 1: Check if DataFrame is already aligned with specifications
    is_aligned = True
    for col in df.columns:
        col_dtype = cols_metadata[col]['dtype']
        current_dtype = df[col].dtype

        if col_dtype == CATEGORICAL_FLAG:
            # Should be string type
            if current_dtype != 'string':
                is_aligned = False
                break
        elif col_dtype == NUMERICAL_FLAG:
            # Should be numeric type (float64, int64, etc.)
            if not pd.api.types.is_numeric_dtype(current_dtype):
                is_aligned = False
                break
        else:
            # dtype is None - should be NaN-only column
            if (
                current_dtype != 'object'
                and current_dtype != 'string'
                and not pd.api.types.is_numeric_dtype(current_dtype)
            ):
                is_aligned = False
                break

    # If already aligned, return as-is
    if is_aligned:
        num_cols_names = [col for col, md in cols_metadata.items() if md['dtype'] == NUMERICAL_FLAG]
        num_cols_names = None if len(num_cols_names) == 0 else num_cols_names
        return df, num_cols_names

    # Step 2: Not aligned - check if all dtypes are string
    all_string = all(df[col].dtype == 'string' for col in df.columns)

    if not all_string:
        # Raise error with details about mismatched columns
        mismatched = [col for col in df.columns if df[col].dtype != 'string']
        raise ValueError(
            f"DataFrame dtypes don't match metadata specifications and not all columns are string type. "
            f'Mismatched columns: {mismatched}. '
            f'Their dtypes: {[str(df[col].dtype) for col in mismatched]}'
        )

    # Step 3: All string - safe to convert
    calibrated_df = df.copy()

    for col in calibrated_df.columns:
        col_dtype = cols_metadata[col]['dtype']

        if col_dtype == CATEGORICAL_FLAG:
            # Convert to string type (may already be string)
            calibrated_df[col] = calibrated_df[col].astype('string')
        elif col_dtype == NUMERICAL_FLAG:
            # Convert to numeric with error handling
            calibrated_df[col] = pd.to_numeric(calibrated_df[col], errors='coerce').astype('float')
        else:
            # dtype is None - should be NaN-only column
            assert col_dtype is None and calibrated_df[col].isna().all(), (
                f"Column '{col}' has dtype=None in metadata but is not all NaN. "
                f'Non-NaN values found: {calibrated_df[col].dropna().head().tolist()}'
            )

    # Extract numerical column names
    num_cols_names = [col for col, md in cols_metadata.items() if md['dtype'] == NUMERICAL_FLAG]

    # Convert empty list to None
    num_cols_names = None if len(num_cols_names) == 0 else num_cols_names

    return calibrated_df, num_cols_names


class TabularMetadata:
    mix_data_metadata_filename = 'mix_data_cols_metadata.json'
    data_metadata_filename = 'raw_data_cols_metadata.json'

    mix_orig_data_type_filename = 'data_mix_cols_dtype.json'

    def __init__(self, data, mix_data, save_dir):
        self.mix_data = mix_data
        self.save_dir = save_dir
        # the n_unique_val stored here dose not include the nan value
        self.cols_metadata = {col: {'dtype': None, 'mean_or_mode': None, 'n_unique_val': None} for col in data.columns}

    def get_cols_nunique_ls(self):
        return [
            metadata['n_unique_val'] for col, metadata in self.cols_metadata.items() if metadata['dtype'] is not None
        ]

    def _try_get_trn_metadata(self):
        # If there is already metadata files built during training, must follow them.
        # (if there is, it means that current dataset is for test)
        if self.mix_data:
            # during training
            meta_filepath = os.path.join(self.save_dir, TabularMetadata.mix_data_metadata_filename)
        else:
            # during training
            meta_filepath = os.path.join(self.save_dir, TabularMetadata.data_metadata_filename)
        # if there is (current dataset is for test), directly copy it,
        # (respect the dataset metadata that used to train the model)
        if os.path.exists(meta_filepath):
            with open(meta_filepath, 'r') as f:
                cols_metadata = json.load(f)
                return cols_metadata
        else:
            return None

    def is_data_schema_consistent(self):
        # This only tests the schema, not the values.
        # In real-world scenarios, when training on one dataset and testing
        # on multiple datasets in the future, additional validation may be needed.
        # For example, checking how the values in the table align with the
        # original training dataset. Additionally, the schema could theoretically be a subset
        # of the original schema.
        cols_metadata = self._try_get_trn_metadata()
        if cols_metadata is not None:
            return set(self.cols_metadata.keys()) == set(cols_metadata.keys())
        else:
            # no history training dataset, no need to consider this
            return True

    def update_cols_dtype(self, data, data_path):
        cols_metadata = self._try_get_trn_metadata()
        if cols_metadata is not None:
            for col in data.columns:
                self.cols_metadata[col]['dtype'] = cols_metadata[col]['dtype']
        else:
            # (it means that current dataset is for training)
            if self.mix_data:
                # check if come with the dataset
                meta_filepath = os.path.join(os.path.dirname(data_path), TabularMetadata.mix_orig_data_type_filename)
                assert os.path.exists(meta_filepath)
                with open(meta_filepath, 'r') as f:
                    cols_metadata = json.load(f)
                # Empty cols also have dtype in this file (most likely be marked as str),
                # so I could not just copy the record like above, which will make the
                # empty cols indistinguishable. Instead, by jump pass these empty cols,
                # their dtype will be None, which could be used later in test phase to
                # remove these cols since the model do not have the capability to deal such cols
                for col in data.columns:
                    if data[col].isna().all():
                        # so that data type in the record will be None
                        continue
                    else:
                        self.cols_metadata[col]['dtype'] = cols_metadata[col]['dtype']
            else:
                # all cols will be seen as categorical
                for col in data.columns:
                    if data[col].isna().all():
                        # so that data type in the record will be None
                        continue
                    else:
                        self.cols_metadata[col]['dtype'] = CATEGORICAL_FLAG

    def update_cols_metadata(self, data):
        cols_metadata = self._try_get_trn_metadata()
        if cols_metadata is not None:
            self.cols_metadata = cols_metadata
        else:
            # (if there are not, current dataset is for training)
            for col in data.columns:
                #  If it is an empty column, leave them as None
                if self.cols_metadata[col]['dtype'] is None:
                    assert self.cols_metadata[col]['mean_or_mode'] is None
                    assert self.cols_metadata[col]['n_unique_val'] is None
                elif self.cols_metadata[col]['dtype'] == CATEGORICAL_FLAG:
                    # mode_value = data[col].mode(dropna=False)[0]
                    # n_unique_val = data[col].nunique(dropna=False)

                    # I chose not to preserve the nan values if they are the majority
                    mode_value = data[col].mode()[0]
                    n_unique_val = data[col].nunique(dropna=True)

                    self.cols_metadata[col]['mean_or_mode'] = mode_value
                    self.cols_metadata[col]['n_unique_val'] = n_unique_val
                elif self.cols_metadata[col]['dtype'] == NUMERICAL_FLAG:
                    mean_value = data[col].mean()
                    n_unique_val = data[col].nunique(dropna=True)
                    self.cols_metadata[col]['mean_or_mode'] = mean_value
                    self.cols_metadata[col]['n_unique_val'] = n_unique_val

    def save_cols_metadata(self):
        if self.mix_data:
            with open(os.path.join(self.save_dir, TabularMetadata.mix_data_metadata_filename), 'w') as f:
                json.dump(self.cols_metadata, f, indent=4)
        else:
            with open(os.path.join(self.save_dir, TabularMetadata.data_metadata_filename), 'w') as f:
                json.dump(self.cols_metadata, f, indent=4)


class CustomCatTransformer:
    def __init__(self):
        self.label_dict = {}  # value -> label
        self.reverse_dict = {}  # label -> value
        self.is_fitted = False

    def _get_label(self, key):
        """return nan for missing keys"""
        return self.label_dict.get(key, np.nan)

    def _get_value(self, key):
        """return nan for missing keys"""
        return self.reverse_dict.get(key, np.nan)

    def fit(self, series):
        """Fit the encoder on a series."""
        unique_values = series.dropna().unique()
        for idx, val in enumerate(unique_values):
            self.label_dict[val] = idx
            self.reverse_dict[idx] = val
        self.is_fitted = True
        return self

    def transform(self, series):
        if not self.is_fitted:
            raise ValueError('Encoder must be fitted before transform')
        return series.map(self._get_label)

    def fit_transform(self, series):
        return self.fit(series).transform(series)

    def inverse_transform(self, series):
        if not self.is_fitted:
            raise ValueError('Encoder must be fitted before inverse_transform')
        return series.map(self._get_value)

    def encode_value(self, val, encode_mode='onehot'):
        """Encode a valid (non-NaN) label. Callers are responsible for substituting
        a valid label and tracking missingness via a mask; this function has no
        notion of NaN."""
        if encode_mode == 'onehot':
            num_cats = len(self.label_dict)
            one_hot = [0] * num_cats
            # the label starts from 0
            one_hot[int(val)] = 1
            return one_hot
        elif encode_mode == 'analog':
            num_cats = len(self.label_dict)
            # the label starts from 0, so labels range [0, num_cats - 1]
            width = max(1, math.ceil(math.log2(num_cats)))
            # Convert integer to a list of binary bits (LSB first).
            # Uses built-in bin() and list comprehension for efficiency.
            # Remove '0b' prefix, reverse string, convert each char to int
            encoded_value = [int(bit) for bit in bin(int(val))[2:][::-1]]
            assert len(encoded_value) <= width
            encoded_value += [0] * (width - len(encoded_value))
            encoded_value = [1 if x == 1 else -1 for x in encoded_value]
            # encoded_value = [0.5 if x == 1 else -0.5 for x in encoded_value]
            return encoded_value
        else:
            raise NotImplementedError

    def decode_value(
        self,
        val: torch.Tensor,
        unique_val,
        encode_mode='onehot',
    ):
        # in 2D shape (batch_size, feature_dim)
        assert len(val.shape) == 2
        if encode_mode == 'onehot':
            assert val.shape[1] == unique_val

            # Choose the largest value (argmax)
            # the label starts from 0, matching the argmax index directly
            processed = torch.argmax(val, dim=1)

            # Choose the value closest to 1 (minimum absolute distance to 1)
            # abs_distance_to_1 = torch.abs(val - 1.0)
            # processed = torch.argmin(abs_distance_to_1, dim=1)

            return processed
        elif encode_mode == 'analog':
            # Note that there may be generations outside the space of categories
            # due to the combination of the current bit width, which could generate
            # values larger than the actual number of available categories.
            # Convert positive values to 1 and negative/zero values to 0
            val = (val > 0).float()
            # Create position weights: 2^i for each position i
            positions = torch.arange(val.shape[1], device=val.device, dtype=torch.float32)
            weights = 2**positions
            # Compute binary encoding in one operation
            # (batch_size, feature_dim) @ (feature_dim,) -> (batch_size,)
            encoded = torch.matmul(val.float(), weights)
            # seems not necessary, if the converted value is out of range,
            # when the transformer map it back (using dict internally),
            # the value will be automatically mapped to nan.
            # encoded[encoded > unique_val] = float('nan')
            return encoded
        else:
            raise NotImplementedError


class CustomNumTransformer:
    def __init__(self, transformer_type='quantile', **kwargs):
        self.transformer_type = transformer_type.lower()
        self.kwargs = kwargs

        # Initialize the appropriate transformer
        if self.transformer_type == 'quantile':
            self.transformer = QuantileTransformer(**kwargs)
        elif self.transformer_type == 'standard':
            self.transformer = StandardScaler(**kwargs)
        elif self.transformer_type == 'minmax':
            self.transformer = MinMaxScaler(**kwargs)
        else:
            raise ValueError(
                f"Unsupported transformer_type: {transformer_type}. Choose from: 'quantile', 'standard', 'minmax'"
            )

        self.is_fitted = False

    def fit(self, series):
        """
        It seems that the QuantileTransformer is not handling datasets
        with or without NaN values in the same way consistently,
        even though it should, according to its documentation.
        """
        # Extract non-NaN values and reshape for sklearn
        non_nan_values = series.dropna().values.reshape(-1, 1)
        if len(non_nan_values) == 0:
            raise ValueError('Cannot fit transformer on series with all NaN values')

        # Fit the transformer
        self.transformer.fit(non_nan_values)
        self.is_fitted = True
        return self

    def transform(self, series):
        if not self.is_fitted:
            raise ValueError('Transformer must be fitted before transform')

        # Create a copy to preserve the index
        result = series.copy()

        # Get mask for non-NaN values
        non_nan_mask = ~series.isna()

        if non_nan_mask.any():
            # Transform only non-NaN values
            non_nan_values = series[non_nan_mask].values.reshape(-1, 1)
            transformed_values = self.transformer.transform(non_nan_values).flatten()

            # Update only non-NaN values
            result[non_nan_mask] = transformed_values

        return result

    def fit_transform(self, series):
        return self.fit(series).transform(series)

    def inverse_transform(self, series):
        if not self.is_fitted:
            raise ValueError('Transformer must be fitted before inverse_transform')

        # Create a copy to preserve the index
        result = series.copy()

        # Get mask for non-NaN values
        non_nan_mask = ~series.isna()

        if non_nan_mask.any():
            # Inverse transform only non-NaN values
            non_nan_values = series[non_nan_mask].values.reshape(-1, 1)
            inverse_transformed_values = self.transformer.inverse_transform(non_nan_values).flatten()

            # Update only non-NaN values
            result[non_nan_mask] = inverse_transformed_values

        return result


class TabularTransformer:
    mix_num_transformer_filename = 'mix_num_transformer.pkl'
    mix_cat_transformer_filename = 'mix_cat_transformer.pkl'

    cat_transformer_filename = 'raw_cat_transformer.pkl'

    def __init__(
        self,
        data: pd.DataFrame,
        metadata: TabularMetadata,
        num_enc_mode='quantile',
        cat_enc_mode='onehot',
        num_ext_cols=None,
    ):
        self.num_enc_mode = num_enc_mode
        self.cat_enc_mode = cat_enc_mode
        self.data = data
        self.metadata = metadata

        self.num_cols_names = [
            column for column in self.data.columns if pd.api.types.is_numeric_dtype(self.data[column])
        ]
        self.cat_cols_names = [
            column for column in self.data.columns if not pd.api.types.is_numeric_dtype(self.data[column])
        ]
        self.ext_cols_names = []
        if num_ext_cols is not None:
            self.ext_cols_names = list(self.data.columns[-num_ext_cols:])

        # [(name, data_type, dim), ...] , used in the training,
        # e.g., to split the input into features
        self.name_type_dim_ls = self._get_name_type_dim_ls()

        self.cat_transformers = self._get_cat_transformer()
        self.num_transformers = self._get_num_transformer()

        # per-column pools of valid (non-NaN) transformed values, used to fill in
        # missing/out-of-vocabulary values with a plausible representation instead
        # of a fixed 0 sentinel (the mask still marks them as missing)
        self.valid_value_pools = self._build_valid_value_pools()

        # used outside this class for the model
        self.num_cols_index = [
            i for i, column in enumerate(self.data.columns) if pd.api.types.is_numeric_dtype(self.data[column])
        ]
        self.cat_cols_index = [
            i for i, column in enumerate(self.data.columns) if not pd.api.types.is_numeric_dtype(self.data[column])
        ]
        self.ext_cols_index = []
        if num_ext_cols is not None:
            self.ext_cols_index = list(range(len(self.data.columns) - num_ext_cols, len(self.data.columns)))

        self.index2name = dict(enumerate(self.data.columns))
        self.name2index = {name: idx for idx, name in self.index2name.items()}

        if num_ext_cols is not None:
            # only record the dim of the columns that are not external knowledge,
            # since the feature-wise net is build based on the length of this list,
            # and we do not need to build nets for the external columns
            self.dim_data_ls = [
                len(dim_ls) for col_name, _, dim_ls in self.name_type_dim_ls if col_name not in self.ext_cols_names
            ]
        else:
            self.dim_data_ls = [len(dim_ls) for _, _, dim_ls in self.name_type_dim_ls]

        self.num_dims_ls = [self.dim_data_ls[i] for i in self.num_cols_index]
        self.cat_dims_ls = [self.dim_data_ls[i] for i in self.cat_cols_index]

    def _build_valid_value_pools(self):
        """
        Build, per column, the array of valid (non-NaN) transformed values, i.e.,
        categorical labels or transformed numerical values. Used to substitute
        missing/out-of-vocabulary values with a randomly chosen valid one.
        """
        pools = {}
        for col in self.data.columns:
            if col in self.cat_transformers:
                transformed_col = self.cat_transformers[col].transform(self.data[col])
            elif col in self.num_transformers:
                transformed_col = self.num_transformers[col].transform(self.data[col])
            else:
                continue
            pools[col] = transformed_col.dropna().values
        return pools

    def _sample_valid_value(self, col_name):
        return np.random.choice(self.valid_value_pools[col_name])

    def process_row(self, row, mode='origin'):
        assert mode in ['origin', 'encode']
        encoded_values = []
        encoded_mask = []
        if mode == 'origin':  # without encoding the categorical values
            encoded_mask = (~pd.isna(row)).astype(int).tolist()
            filled_row = row.copy()
            for col_name in row.index[pd.isna(row)]:
                filled_row[col_name] = self._sample_valid_value(col_name)
            encoded_values = filled_row.tolist()
        elif mode == 'encode':  # encode the categorical values
            for col_name, value in row.items():
                is_missing = pd.isna(value)
                if self.metadata.cols_metadata[col_name]['dtype'] == CATEGORICAL_FLAG:  # If column is categorical
                    label = self._sample_valid_value(col_name) if is_missing else value
                    enc_val = self.cat_transformers[col_name].encode_value(label, encode_mode=self.cat_enc_mode)
                    encoded_values.extend(enc_val)
                    encoded_mask.extend([0 if is_missing else 1] * len(enc_val))
                else:  # Numerical column
                    encoded_values.append(self._sample_valid_value(col_name) if is_missing else value)
                    encoded_mask.append(0 if is_missing else 1)
        else:
            raise ValueError(f'Invalid mode: {mode}')
        return encoded_values, encoded_mask

    def get_transformed_data(self):
        """
        Transform both numerical and categorical columns in self.data using
        the corresponding transformers.
        """
        # Create a copy of the original dataframe
        transformed_df = self.data.copy()
        # no empty columns
        assert not transformed_df.isna().all().any()

        for col in transformed_df:
            if col in self.cat_transformers:
                transformed_df[col] = self.cat_transformers[col].transform(self.data[col])
            elif col in self.num_transformers:
                transformed_df[col] = self.num_transformers[col].transform(self.data[col])
            else:
                raise ValueError(f'No transformer found for categorical column: {col}')

        return transformed_df

    def _get_name_type_dim_ls(self):
        # self.cols_metadata = {col: {'dtype': None, 'mean_or_mode': None, 'n_unique_val': None} for col in data.columns}
        name_type_dim_ls = []
        dim_start = 0
        for col in self.data.columns:
            col_name = col
            col_dtype = self.metadata.cols_metadata[col]['dtype']
            if col_dtype == CATEGORICAL_FLAG:
                if self.cat_enc_mode == 'onehot':
                    unique_val = self.metadata.cols_metadata[col]['n_unique_val']
                    dim_ls = list(range(dim_start, dim_start + unique_val))
                    dim_start = dim_start + unique_val
                elif self.cat_enc_mode == 'analog':
                    unique_val = self.metadata.cols_metadata[col]['n_unique_val']
                    # the label starts from 0, so labels range [0, unique_val - 1]
                    width = max(1, math.ceil(math.log2(unique_val)))
                    dim_ls = list(range(dim_start, dim_start + width))
                    dim_start = dim_start + width
                else:
                    raise ValueError(f'categorical column encoding method not defined: {col}')
            else:
                dim_ls = [dim_start]
                dim_start += 1
            name_type_dim_ls.append((col_name, col_dtype, dim_ls))
        return name_type_dim_ls

    def _get_num_transformer(self):
        # only in the mix data mode, there will be numerical values
        if not self.metadata.mix_data:
            return None
        num_transformers = {}
        num_transformer_path = os.path.join(self.metadata.save_dir, TabularTransformer.mix_num_transformer_filename)
        if os.path.exists(num_transformer_path):
            # (means we are in test, and should use the one built in the training)
            with open(num_transformer_path, 'rb') as f:
                num_transformers = pickle.load(f)
                return num_transformers
        else:
            for col_name in self.num_cols_names:
                # todo: may test the parameters
                if self.num_enc_mode == 'quantile':
                    transformers = CustomNumTransformer(
                        transformer_type='quantile',
                        output_distribution='normal',
                        n_quantiles=max(min(self.data.shape[0] // 10, 1000), 10),
                        subsample=int(1e9),
                    )
                elif self.num_enc_mode == 'standard':
                    transformers = CustomNumTransformer(transformer_type='standard')
                elif self.num_enc_mode == 'minmax':
                    transformers = CustomNumTransformer(transformer_type='minmax')
                else:
                    raise ValueError(
                        f'Unsupported transformer_type: {self.num_enc_mode}. '
                        "Choose from: 'quantile', 'standard', 'minmax'"
                    )
                transformers = transformers.fit(self.data[col_name])
                num_transformers[col_name] = transformers
            return num_transformers

    def _get_cat_transformer(self):
        cat_transformers = {}
        # if there are stored transformers files, use it
        if self.metadata.mix_data:
            cat_transformer_path = os.path.join(self.metadata.save_dir, TabularTransformer.mix_cat_transformer_filename)
        else:
            cat_transformer_path = os.path.join(self.metadata.save_dir, TabularTransformer.cat_transformer_filename)
        if os.path.exists(cat_transformer_path):
            with open(cat_transformer_path, 'rb') as file:
                cat_transformer = pickle.load(file)
                return cat_transformer

        # if there are none, create it
        for col_name in self.cat_cols_names:
            encoder = CustomCatTransformer()
            cat_transformers[col_name] = encoder.fit(self.data[col_name])
        return cat_transformers

    def save_transformers(self):
        if self.metadata.mix_data:
            with open(
                os.path.join(self.metadata.save_dir, TabularTransformer.mix_cat_transformer_filename), 'wb'
            ) as file:
                pickle.dump(self.cat_transformers, file)
            with open(
                os.path.join(self.metadata.save_dir, TabularTransformer.mix_num_transformer_filename), 'wb'
            ) as file:
                pickle.dump(self.num_transformers, file)
        else:
            with open(os.path.join(self.metadata.save_dir, TabularTransformer.cat_transformer_filename), 'wb') as file:
                pickle.dump(self.cat_transformers, file)


class TabularDataset(Dataset):
    def __init__(
        self,
        csv_file,
        mix_data,
        save_dir,
        num_enc_mode='quantile',
        cat_enc_mode='onehot',
        length=None,
        sample_mode='transformed_pair',
        data_expansion=None,
        use_constraints=False,
    ):
        self.csv_file = csv_file
        self.mix_data = mix_data
        # This directory must match the one used during training as it contains essential
        # files (like transformers) needed for dataset preparation. When applying the model
        # to a new dataset, the schema MUST be identical to or a subset (theoretically, but not
        # implemented in this code repository) of the original schema . Additionally,
        # the values in each column should better match or be a subset of the original values
        # (out-of-vocabulary values will be replaced with NaN, and many of such cased may affect
        # the performance).
        self.save_dir = save_dir
        self.num_enc_mode = num_enc_mode
        self.cat_enc_mode = cat_enc_mode
        self.length = length
        self.sample_mode = sample_mode
        self.data_expansion = data_expansion
        self.use_constraints = use_constraints

        assert self.sample_mode in ['single', 'transformed_pair']

        # expand the data based on the external knowledge
        self.data_expansion = data_expansion
        self.new_csv_file, self.num_ext_cols = None, None
        if self.data_expansion is not None:
            # num_ext_cols record the number of columns containing external knowledge.
            # (these columns will be arranged as the last few columns of the table.）
            self.new_csv_file, self.num_ext_cols = self.expand_data()
            self.csv_file = self.new_csv_file

        # modify the dataset based on the constraint provided by the users
        if self.use_constraints:
            self.new_csv_file = self.filter_with_constraints()
            self.csv_file = self.new_csv_file

        # After filtering with constraints, numeric-looking categorical values (e.g., ZipCode: "12345")
        # may be loaded as float64 due to NaN presence, causing unwanted ".0" suffix ("12345.0")
        # that persists even after .astype('string') in calibrate_cols_type().
        # Example: Without dtype='string': "12345" -> 12345.0 -> "12345.0" (unwanted)
        #          With dtype='string':    "12345" -> "12345" -> "12345" (correct)
        # Note: dtype=str and dtype='string' both work.
        # self.data = pd.read_csv(self.csv_file, dtype=str)
        self.data = pd.read_csv(self.csv_file, dtype='string')

        # prepare the dtype for each col first
        self.metadata = TabularMetadata(self.data, self.mix_data, self.save_dir)
        assert self.metadata.is_data_schema_consistent(), 'schema mismatched with the training data'
        self.metadata.update_cols_dtype(self.data, self.csv_file)

        # this has to be done after the dtype metadata of cols has updated
        self.calibrate_cols_type()

        # must happen after the dtype of cols has been calibrated
        self.metadata.update_cols_metadata(self.data)
        self.remove_empty_cols()

        # must happen after the empty cols has been removed
        self.transformer = TabularTransformer(
            self.data, self.metadata, self.num_enc_mode, self.cat_enc_mode, self.num_ext_cols
        )

        # ok to save them again in reference phase
        self.metadata.save_cols_metadata()
        self.transformer.save_transformers()

        self.data = self.transformer.get_transformed_data()

        self.cols_nunique_ls = self.metadata.get_cols_nunique_ls()

    def filter_with_constraints(self):
        def filter_on_column(series, pattern):
            original_valid_count = series.notna().sum()
            validated = series.apply(lambda x: x if pd.notna(x) and re.match(pattern, str(x)) else np.nan)
            final_valid_count = validated.notna().sum()
            n_changes = original_valid_count - final_valid_count

            # # Create detailed change report
            # changes = []
            # for orig, new in zip(series, validated):
            #     if pd.notna(orig) and pd.isna(new):  # Only count values that were changed to NaN
            #         changes.append(f"{orig} -> NaN")
            # return validated, values_changed, changes
            return validated, n_changes

        # todo: maybe store the constraints in a file?
        if 'hospital' in self.csv_file.lower():
            new_csv_file = os.path.join(self.save_dir, 'dirty_filtered_with_UCs.csv')
            if os.path.exists(new_csv_file):
                # it's already been built, we are in sampling mode
                return new_csv_file

            validation_patterns = {
                'ProviderNumber': r'^[1-9][0-9]{4}$',
                'ZipCode': r'^[1-9][0-9]{4}$',
                'PhoneNumber': r'^[1-9][0-9]{9}$',
            }
            df = pd.read_csv(self.csv_file)
            mod_rec = {}
            for column, pattern in validation_patterns.items():
                df[column], n_changes = filter_on_column(df[column], pattern)
                mod_rec['col_name'] = column
                mod_rec['col_n_changes'] = n_changes
            df.to_csv(new_csv_file, index=False)
            return new_csv_file

    def expand_data(self):
        # todo: implement the real expansion with external knowledage
        # todo: when in mix mode, remember to deal with the data dtype json file
        new_csv_file = os.path.join(self.save_dir, 'dirty_ext.csv')
        # A general correctness check should also include a condition indicating whether
        # the current dataset matches the one used in training. However, I'll leave this
        # for now since I won't be using different test datasets in my study.
        if os.path.exists(new_csv_file):
            # Just read the headers to get column counts
            original_cols = pd.read_csv(self.csv_file, nrows=0).columns
            expanded_cols = pd.read_csv(new_csv_file, nrows=0).columns
            num_new_columns = len(expanded_cols) - len(original_cols)
            return new_csv_file, num_new_columns

        # If file doesn't exist, proceed with expansion
        df = pd.read_csv(self.csv_file)
        random_columns = np.random.choice(df.columns, 2, replace=False)
        df[f'{random_columns[0]}_ext'] = df[random_columns[0]]
        df[f'{random_columns[1]}_ext'] = df[random_columns[1]]
        df.to_csv(new_csv_file, index=False)
        return new_csv_file, 2

    def remove_empty_cols(self):
        nan_cols_names = [
            column for column in self.data.columns if self.metadata.cols_metadata[column]['dtype'] is None
        ]
        # self.data = self.data.dropna(how='all')
        self.data = self.data.drop(columns=nan_cols_names)

    def calibrate_cols_type(self):
        cols_metadata = self.metadata.cols_metadata
        for col in self.data.columns:
            if cols_metadata[col]['dtype'] == CATEGORICAL_FLAG:
                self.data[col] = self.data[col].astype('string')
                # self.data[col] = self.data[col].astype(str)
            elif cols_metadata[col]['dtype'] == NUMERICAL_FLAG:
                self.data[col] = pd.to_numeric(self.data[col], errors='coerce').astype('float')
            else:
                assert cols_metadata[col]['dtype'] is None and self.data[col].isna().all()

    def inverse_output2label(self, output: torch.Tensor, encoded_output=True):
        # convert encoded categorical values to original int label
        #  and convert the output tensor to dataframe
        orig_tensor_dic = {}
        if encoded_output:
            results = {}
            # record the tensor produced by the model, indexed by the column name,
            # mainly for experiments results analysis
            # the output contain categorical values that's in encoded state, e.g., one-hot encoded
            for name, dtype, dim_ls in self.transformer.name_type_dim_ls:
                # some operation on the name, dtype, dim_ls
                if name in self.transformer.ext_cols_names:
                    continue  # skip the external columns
                feature_slice = output[:, dim_ls]
                if dtype == CATEGORICAL_FLAG:
                    n_unique_val = self.metadata.cols_metadata[name]['n_unique_val']
                    processed = self.transformer.cat_transformers[name].decode_value(
                        feature_slice,
                        unique_val=n_unique_val,
                        encode_mode=self.cat_enc_mode,
                    )
                else:
                    assert feature_slice.shape[1] == 1
                    processed = feature_slice.squeeze(1)
                orig_tensor_dic[name] = feature_slice
                results[name] = processed
            df = pd.DataFrame(results)
        else:
            # categorical values in the output are in int label state
            # (for example, not one-hot encoded)
            # this case is for test
            col_names = [
                name for name, _, _ in self.transformer.name_type_dim_ls if name not in self.transformer.ext_cols_names
            ]
            assert output.shape[-1] == len(col_names)
            orig_tensor_dic = {name: output[:, i].unsqueeze(1) for i, name in enumerate(col_names)}
            df = pd.DataFrame(output, columns=col_names)

        return df, orig_tensor_dic

    def inverse_label2domain(self, label_df, calibrate_num_cols=True):
        # !!! important to use the copy of it here, since the label_df used outside this function elsewhere
        df = label_df.copy()
        # inverse to original domain
        for col_name, col_dtype, _ in self.transformer.name_type_dim_ls:
            if col_name in self.transformer.ext_cols_names:
                continue  # skip the external columns
            if col_dtype == CATEGORICAL_FLAG:
                df[col_name] = self.transformer.cat_transformers[col_name].inverse_transform(df[col_name])
                df[col_name] = df[col_name].astype(dtype='string')
            elif col_dtype == NUMERICAL_FLAG:
                df[col_name] = self.transformer.num_transformers[col_name].inverse_transform(df[col_name])
                df[col_name] = df[col_name].apply(pd.to_numeric)
            else:
                raise ValueError(f'Column {col_name} with dtype {col_dtype} not supported')

        # change the numerical column values to the closest one from the original column values
        # note: must after the generated numerical data has been transformed back to it's original domain.
        if calibrate_num_cols:
            # DXY: the code has been check and it worked out correctly
            for col_name in df.columns:
                if self.metadata.cols_metadata[col_name]['dtype'] == NUMERICAL_FLAG:
                    # Reload the data because the original data has been normalized and can no longer be used here
                    orig_col = pd.read_csv(self.csv_file, usecols=[col_name], dtype={col_name: float})

                    # Update each value in the resulting DataFrame to match the closest value
                    unique_values = orig_col.iloc[:, 0].dropna().unique().reshape(-1, 1)
                    dist_matrix = distance.cdist(unique_values, df[[col_name]], metric='euclidean')
                    closest_indices = np.argmin(dist_matrix, axis=0)
                    closest_values = unique_values[closest_indices].flatten()
                    df[col_name] = closest_values

        # let the columns of the generated data be the same of the original
        orig_cols = pd.read_csv(self.csv_file, nrows=0).columns.tolist()
        # The `csv_files` may contain external knowledge columns that should
        # be excluded before using them to reindex the DataFrame.
        orig_cols = [col for col in orig_cols if col not in self.transformer.ext_cols_names]
        df = df.reindex(columns=orig_cols)

        return df

    def __len__(self):
        # the __getitem__ use the idx iteratively,
        # so the length here is flexible
        return len(self.data) if self.length is None else self.length

    def __getitem__(self, idx):
        # trn data are randomly built, len may exceed the actually len
        idx = idx % len(self.data)
        row = self.data.iloc[idx]

        orig_values, orig_mask = self.transformer.process_row(row, mode='origin')
        orig_values = torch.tensor(orig_values, dtype=torch.float32)
        orig_mask = torch.tensor(orig_mask, dtype=torch.bool)

        if self.sample_mode == 'single':
            return {'idx': idx, 'orig_values': orig_values, 'orig_mask': orig_mask}
        elif self.sample_mode == 'transformed_pair':
            # original value is used as the conditions, which could be
            # encoded with different encoder model.
            # the transformed data is used by the diffusion model,
            # which require specifically encoded data, such as
            # one-hot encoded categorical data

            if self.data_expansion:
                # remove external knowledge columns because the
                # encoded data we are going to build in the following
                # is about the data we need to repair.
                row = row.drop(self.transformer.ext_cols_names)

            encoded_values, encoded_mask = self.transformer.process_row(row, mode='encode')
            encoded_values = torch.tensor(encoded_values, dtype=torch.float32)
            encoded_mask = torch.tensor(encoded_mask, dtype=torch.bool)
            return {
                'idx': idx,
                'orig_values': orig_values,
                'orig_mask': orig_mask,
                'encoded_values': encoded_values,
                'encoded_mask': encoded_mask,
            }

    def get_encoded_dataframe(self):
        orig_cols = pd.read_csv(self.csv_file, nrows=0).columns.tolist()
        df = self.data.reindex(columns=orig_cols)
        return df


if __name__ == '__main__':
    save_dir = '/home/dxy/sourcecode/data_repairing/out/hospital'

    # mix_data = False
    # csv_file = '/home/dxy/sourcecode/data_repairing/data/hospital/dirty.csv'

    mix_data = True
    csv_file = '/home/dxy/sourcecode/data_repairing/data/hospital/dirty_mix.csv'

    dataset = TabularDataset(
        csv_file=csv_file,
        mix_data=mix_data,
        save_dir=save_dir,
        num_enc_mode='quantile',
        cat_enc_mode='onehot',
        length=None,
        sample_mode='transformed_pair',  # single, transformed_pair
    )

    # Create a DataLoader
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    # Iterate through the DataLoader
    df = pd.read_csv(csv_file)
    for batch in dataloader:
        idx = batch['idx']
        orig_values = batch['orig_values']
        orig_mask = batch['orig_mask']
        if dataset.sample_mode == 'transformed_pair':
            encoded_values = batch['encoded_values']
            encoded_mask = batch['encoded_mask']

        if dataset.sample_mode == 'single':
            x, _ = dataset.inverse_model_output(orig_values, encoded_output=False)
        else:
            x, _ = dataset.inverse_model_output(encoded_values, encoded_output=True)
        print(x)

        sub_df = df.iloc[idx.numpy()]
        print(sub_df)
        # check the inverse is right
        x = x.reset_index(drop=True)
        sub_df = sub_df.reset_index(drop=True)
        # Create a mask for where sub_df is not NaN
        mask = ~sub_df.isna()
        # Compare the values in x and sub_df where sub_df is not NaN
        comparison = (x == sub_df) | ~mask
        all_match = comparison.all().all()

        print(all_match)
        # if not all_match:
        #     break

        break

    ####################
    transformed_df = dataset.get_encoded_dataframe()
    pass
