import json
import os
from collections import Counter
from itertools import accumulate

import pandas as pd
import torch
from torch.utils.data import Dataset


class TabularCellDataset(Dataset):
    """
    Row-wise dataset that encodes every cell's whole value as one category of
    its column. Each column has its own value vocab (the sorted unique non-NaN
    values of that column), so a cell's onehot is `col_dims[k]` wide, and a
    row's onehot is the concatenation of its columns' onehots, `onehot_dim`
    wide in total -- see `col_offsets` for the per-column slice boundaries.

    A sample's `value_ids` holds one *global* id per column, i.e. the column's
    offset plus the value's index in that column's vocab, so ids of different
    columns never collide; a NaN cell gets `nan_id` (== onehot_dim) instead.
    `cell_mask` is False at NaN cells. Both are 1-D with shape [n_cols]
    (batched: [batch_size, n_cols]).

    `argmax_cells` and `decode` are the inverse of this encoding: the former
    argmaxes each column's slice of a predicted onehot into a local value id,
    the latter maps the ids of one or more samples back into values via the
    column vocabs and majority-votes each cell over the samples.
    """

    def __init__(self, csv_file, value_vocab_path, length=None):
        self.csv_file = csv_file
        self.value_vocab_path = value_vocab_path
        # when set, __len__ reports this instead of the real row count, so an
        # epoch is measured in number of iterations (batches) rather than rows
        self.length = length

        self.data = pd.read_csv(csv_file, dtype='string')
        # all-NaN columns have no value to put in a vocab and would only get an
        # empty onehot, so drop them before anything else is computed
        self.data = self.data.dropna(axis='columns', how='all')

        # per-column list of values, the index of a value being its local id
        self.col_vocabs = self._load_or_build_vocab()
        self.val2id = [{val: idx for idx, val in enumerate(vocab)} for vocab in self.col_vocabs]
        self.col_dims = [len(vocab) for vocab in self.col_vocabs]
        # start offset of every column's slice within a concatenated row onehot
        self.col_offsets = list(accumulate([0] + self.col_dims))
        self.onehot_dim = self.col_offsets[-1]
        self.nan_id = self.onehot_dim

        # the whole table pre-encoded once, so __getitem__ is a plain lookup
        self.value_ids, self.cell_mask = self._encode_table()

    def _load_or_build_vocab(self):
        if os.path.exists(self.value_vocab_path):
            with open(self.value_vocab_path, 'r') as f:
                vocab = json.load(f)
            assert list(vocab) == list(self.data.columns), (
                f'value vocab {self.value_vocab_path} does not match the columns of {self.csv_file}'
            )
            return [vocab[col] for col in self.data.columns]

        # sorted so the vocab is deterministic
        vocab = {col: sorted(self.data[col].dropna().unique().tolist()) for col in self.data.columns}

        os.makedirs(os.path.dirname(self.value_vocab_path), exist_ok=True)
        with open(self.value_vocab_path, 'w') as f:
            json.dump(vocab, f, indent=4)

        return [vocab[col] for col in self.data.columns]

    def _encode_table(self):
        value_ids = torch.full((len(self.data), len(self.data.columns)), self.nan_id, dtype=torch.long)
        cell_mask = torch.zeros((len(self.data), len(self.data.columns)), dtype=torch.bool)
        for ci, col in enumerate(self.data.columns):
            for ri, value in enumerate(self.data[col]):
                if pd.isna(value):
                    continue
                # a value missing from a loaded vocab means the vocab was built from another file
                value_ids[ri, ci] = self.col_offsets[ci] + self.val2id[ci][value]
                cell_mask[ri, ci] = True
        return value_ids, cell_mask

    def to_onehot(self, value_ids, cell_mask):
        """
        value_ids, cell_mask: (bs, n_cols) -> (bs, onehot_dim) float onehots, with
        a 1 at every valid cell's global id; NaN cells stay all zero.
        """
        # NaN ids point one past the end, so scatter into an extra slot and drop it
        onehot = torch.zeros((value_ids.shape[0], self.onehot_dim + 1), device=value_ids.device)
        onehot.scatter_(1, value_ids, cell_mask.float())
        return onehot[:, : self.onehot_dim]

    @staticmethod
    def _vote_cell(candidates, dirty):
        # Counter keeps insertion order, so among tied candidates the first one
        # is the one from the earliest sample
        counts = Counter(candidates)
        top = max(counts.values())
        tied = [c for c, n in counts.items() if n == top]
        return dirty if dirty in tied else tied[0]

    def __len__(self):
        # the __getitem__ wraps idx around, so the length here is flexible
        return len(self.data) if self.length is None else self.length

    def __getitem__(self, idx):
        # len may exceed the actual row count, so wrap the index around
        idx = idx % len(self.data)
        return {
            'value_ids': self.value_ids[idx],
            'cell_mask': self.cell_mask[idx],
        }

    def argmax_cells(self, pred):
        """
        pred: (bs, onehot_dim) predicted x0 -> (bs, n_cols) long, the local id (index
        in the column's vocab) at the argmax of each column's slice.
        """
        return torch.stack([s.argmax(dim=-1) for s in pred.split(self.col_dims, dim=-1)], dim=-1)

    def decode(self, pred_ids):
        """
        pred_ids: (n_samples, n_rows, n_cols) on cpu -- the per-column argmaxed local
        value ids of each sample (see argmax_cells). Each cell takes the value most
        samples agree on; a tie goes to the dirty value if it is among the tied
        values, else to the earliest sample.
        """
        cols = self.data.columns

        out = {}
        for ci, col in enumerate(cols):
            vocab = self.col_vocabs[ci]
            # (n_samples, n_rows) decoded values
            cands = [[vocab[i] for i in s_ids[:, ci].tolist()] for s_ids in pred_ids]
            # a NaN dirty cell is never a candidate, so mapping it to '' just keeps it out of ties
            dirty = self.data[col].fillna('').tolist()
            out[col] = [self._vote_cell(row_cands, d) for row_cands, d in zip(zip(*cands), dirty)]

        df = pd.DataFrame(out, columns=cols)

        # all-NaN columns were dropped from self.data; re-add them (as NA) in
        # the original order so the repaired csv lines up with the dirty one
        orig_cols = pd.read_csv(self.csv_file, dtype='string', nrows=0).columns.tolist()
        return df.reindex(columns=orig_cols)
