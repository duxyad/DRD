import numpy as np
import pandas as pd


class RepairEvaluator:
    """
    Recall, Precision, and F1 metrics include numerical columns when in mixed data mode.
    These numerical values must first be converted to the closest value in the same column.

    The metrics for numerical columns can be computed the same way (more in line with the actual situation.),
     or maintained as their original values.
    """

    def __init__(self, clean_df, repair_df, dirty_df, num_cols_names=None):
        self.clean_df = clean_df
        self.repair_df = repair_df
        self.dirty_df = dirty_df

        self.num_cols_names = num_cols_names

        # num_cols_names may include cols not present in a given df, so keep only existing ones
        self.num_clean_df = clean_df[[c for c in num_cols_names if c in clean_df.columns]] if num_cols_names is not None else None
        self.num_repair_df = repair_df[[c for c in num_cols_names if c in repair_df.columns]] if num_cols_names is not None else None
        self.num_dirty_df = dirty_df[[c for c in num_cols_names if c in dirty_df.columns]] if num_cols_names is not None else None

        self.tp, self.fp, self.fn = self.compute_confusion_matrix()

    @classmethod
    def from_file_path(cls, clean_csv, repair_csv, dirty_csv, num_cols_names=None):
        """
        Load the three CSVs for evaluation.

        Args:
            num_cols_names: List of numerical column names. Those columns are read
                as float; every other column is read as a string. When None (or
                empty), all columns are treated as strings.
        """
        num_cols_names = list(num_cols_names) if num_cols_names else None

        def _read(csv_path):
            df = pd.read_csv(csv_path, dtype=str)
            for col in num_cols_names or []:
                if col in df.columns:
                    df[col] = df[col].astype(float)
            return df

        return cls(_read(clean_csv), _read(repair_csv), _read(dirty_csv), num_cols_names)

    def col_wise_inspect(self):
        """
        to see the performance column-wisely
        """
        # main variable used in this class will be change in the following
        # form the original dataframe to the current column
        # to save some troubles. the main variables are saved
        # here and will be restored at the end of this method
        self.clean_df_tp = self.clean_df
        self.repair_df_tp = self.repair_df
        self.dirty_df_tp = self.dirty_df

        self.num_clean_df_tp = self.num_clean_df
        self.num_repair_df_tp = self.num_repair_df
        self.num_dirty_df_tp = self.num_dirty_df
        ########################################
        column_names = []
        precisions = []
        recalls = []
        f1_scores = []
        nrmse_values = []

        cols_ls = self.repair_df.columns.tolist()
        for col in cols_ls:
            # these df include all the cols
            self.clean_df = self.clean_df_tp[[col]]
            self.repair_df = self.repair_df_tp[[col]]
            self.dirty_df = self.dirty_df_tp[[col]]
            # num dfs only contain some cols, so a check if needed here
            is_num_col = self.num_cols_names is not None and col in self.num_cols_names
            self.num_clean_df = self.num_clean_df_tp[[col]] if is_num_col else None
            self.num_repair_df = self.num_repair_df_tp[[col]] if is_num_col else None
            self.num_dirty_df = self.num_dirty_df_tp[[col]] if is_num_col else None

            # update these values so that the following computations are right
            self.tp, self.fp, self.fn = self.compute_confusion_matrix()

            column_names.append(col)
            precisions.append(self.precision())
            recalls.append(self.recall())
            f1_scores.append(self.f1_score())
            nrmse_values.append(self.num_nrmse())

        df = pd.DataFrame(
            {
                'Column Name': column_names,
                'Recall': recalls,
                'Precision': precisions,
                'F1 Score': f1_scores,
                'NRMSE': nrmse_values,
            }
        )

        ########################################
        # change everything back
        self.clean_df = self.clean_df_tp
        self.repair_df = self.repair_df_tp
        self.dirty_df = self.dirty_df_tp

        self.num_clean_df = self.num_clean_df_tp
        self.num_repair_df = self.num_repair_df_tp
        self.num_dirty_df = self.num_dirty_df_tp

        self.tp, self.fp, self.fn = self.compute_confusion_matrix()
        ########################################
        # add some reference information
        valid_mask = ~self.clean_df.isna()

        df['n_dirty_errors'] = ((self.clean_df != self.dirty_df) & valid_mask).sum(axis=0).values
        df['n_repair_errors'] = ((self.clean_df != self.repair_df) & valid_mask).sum(axis=0).values
        df['n_dirty_uniques'] = self.dirty_df.nunique().values
        df['n_repair_uniques'] = self.repair_df.nunique().values
        df['n_clean_uniques'] = self.clean_df.nunique().values

        return df

    def num_nrmse(self):
        if self.num_clean_df is None:
            return None

        min_vals = self.num_clean_df.min()
        max_vals = self.num_clean_df.max()

        # Normalize both DataFrames using the range of the clean DataFrame columns
        num_clean_df_normalized = (self.num_clean_df - min_vals) / (max_vals - min_vals)
        num_repair_df_normalized = (self.num_repair_df - min_vals) / (max_vals - min_vals)

        # np.mean will not ignore the nan in the dataframe, denominator used
        # in calculating the mean will only account for the non-NaN values，
        # for example, for [1,nan,3] you will get 4/2 instead of 4/3

        # nrmse for all the value
        diff_mask = np.ones_like(self.num_clean_df, dtype=bool)
        squared_diffs = (num_clean_df_normalized[diff_mask] - num_repair_df_normalized[diff_mask]) ** 2
        all_nrmse = np.sqrt(np.mean(squared_diffs))

        # nrmse for only the values that are different between the clean and repair data
        diff_mask = self.num_clean_df != self.num_repair_df
        # if one element is nan and the other is not, their subtraction results will
        # be nan, which will not be count into the results
        squared_diffs = (num_clean_df_normalized[diff_mask] - num_repair_df_normalized[diff_mask]) ** 2
        diff_nrmse = np.sqrt(np.mean(squared_diffs))

        return float(all_nrmse), float(diff_nrmse)

    @staticmethod
    def _eq(df1, df2):
        # NaN-safe equality: two NaNs in the same position are treated as equal,
        # unlike plain `==`/`!=` where NaN never equals anything (including itself)
        return (df1 == df2) | (df1.isna() & df2.isna())

    def compute_confusion_matrix(self):
        # do not consider the nan vales in the clean target dataset,
        valid_mask = ~self.clean_df.isna()
        clean_eq_repair = self._eq(self.clean_df, self.repair_df)
        clean_eq_dirty = self._eq(self.clean_df, self.dirty_df)
        repair_eq_dirty = self._eq(self.repair_df, self.dirty_df)
        # 1. repair and repair it right
        tp = (clean_eq_repair & ~clean_eq_dirty & valid_mask).sum().sum()
        # 1. repair but did not repair it right
        # 2. or 'repair' the ones that is clean and should not be 'repaired'
        fp = (~clean_eq_repair & ~repair_eq_dirty & valid_mask).sum().sum()
        # should be repaired but
        # 1. not be repaired right (could overlap with part of the fp)
        # 2. or not be repaired (unchanged in the process, this could only happen in fn)
        # in anther word, these are the rest of the errors that are not correctly repaired,
        # which is obvious if we consider the recall (who many errors are fixed for all the errors)
        # computed with this.
        fn = (~clean_eq_repair & ~clean_eq_dirty & valid_mask).sum().sum()
        return tp, fp, fn

    def precision(self):
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0

    def recall(self):
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0

    def f1_score(self):
        prec = self.precision()
        rec = self.recall()
        return 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0


if __name__ == '__main__':
    # Example usage
    clean_csv = '/home/dxy/sourcecode/data_repairing/data/hospital/clean.csv'
    dirty_csv = '/home/dxy/sourcecode/data_repairing/data/hospital/dirty.csv'
    repair_csv = (
        '/home/dxy/sourcecode/data_repairing/out/hospital/cache/20250320.162221.214df341-a69e/raw_repaired_samples.csv'
    )
    num_cols_names = None

    # clean_csv = '/home/dxy/sourcecode/data_repairing/data/hospital/clean_mix.csv'
    # dirty_csv = '/home/dxy/sourcecode/data_repairing/data/hospital/dirty_mix.csv'
    # repair_csv = '/home/dxy/sourcecode/data_repairing/out/hospital/cache/20241125.204140/mix_repaired_samples.csv'
    # num_cols_names = ['score', 'sample']

    evaluator = RepairEvaluator.from_file_path(clean_csv, repair_csv, dirty_csv, num_cols_names=num_cols_names)

    df = evaluator.col_wise_inspect()

    print(f'Precision: {evaluator.precision()}')
    print(f'Recall: {evaluator.recall()}')
    print(f'F1 Score: {evaluator.f1_score()}')
    print(f'NRMSE: {evaluator.num_nrmse()}')
