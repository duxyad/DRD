import json
import os
from collections import Counter
from itertools import accumulate

import numpy as np
import pandas as pd
import torch
from rapidfuzz import fuzz
from rapidfuzz.process import cdist, cpdist
from torch.utils.data import Dataset

PAD_TOKEN = '[PAD]'

# cap on the (domain x rows) score matrix decode builds per row chunk
DECODE_SCORE_ELEMS = 1 << 25


class TabularCharDataset(Dataset):
    """
    Row-wise dataset that tokenizes every cell at the character level. Each
    column is padded to the longest cell in *that* column, and the padded
    columns are concatenated left-to-right, so a sample's `char_ids` and
    `char_mask` are both 1-D with shape [sample_length] (batched:
    [batch_size, sample_length]). Every row therefore has the same length, and
    every column always occupies the same fixed-width slice of it -- see
    `col_max_lens` for the per-column widths and `col_offsets` for the slice
    boundaries.
    `char_mask` is False wherever `char_ids` holds [PAD] -- both the padding
    after a cell's real characters and the padding that fills an entirely
    missing (NaN) cell.

    `decode` is the inverse of this encoding: it slices the predicted char ids
    of one or more samples back into per-column strings using `col_offsets`
    and `id2char`, snaps each sample of each cell to its closest value in the
    column's domain (the distinct dirty values), and majority-votes the
    snapped values, accepting the vote only where enough samples agree.

    Columns named in `num_cols` are numerical: each takes a single slot (width
    1, as if it always held one char) whose char id is [PAD] and whose
    char_mask is True unless the cell is NaN; its value, min-max normalized to
    [0, 1] by the column's min / max in csv_file, is given in `num_vals` at
    that slot (0 elsewhere). `num_pos` marks these slots. They take no part in
    the char vocab. `decode` snaps their predicted values to the closest
    domain value by absolute difference instead of fuzz.ratio.
    """

    def __init__(self, csv_file, tokenizer_path, length=None, rebuild_tokenizer=False, num_cols=None):
        self.csv_file = csv_file
        self.tokenizer_path = tokenizer_path
        # when set, the vocab is always rebuilt from csv_file and overwrites the
        # one at tokenizer_path instead of reusing it
        self.rebuild_tokenizer = rebuild_tokenizer
        # when set, __len__ reports this instead of the real row count, so an
        # epoch is measured in number of iterations (batches) rather than rows
        self.length = length

        self.data = pd.read_csv(csv_file, dtype='string')
        # all-NaN columns carry no chars to tokenize and would only pad out
        # every sample, so drop them before anything else is computed
        self.data = self.data.dropna(axis='columns', how='all')

        # numerical columns (those of num_cols present in the data), kept in column order
        num_cols = set(num_cols or [])
        self.is_num_col = [col in num_cols for col in self.data.columns]
        self.num_cols = [col for col, is_num in zip(self.data.columns, self.is_num_col) if is_num]
        # float values of each numerical column (raises on a cell that is not a number)
        # and the min / range of its min-max normalization; a constant column gets
        # range 1, so all its values normalize to 0
        self.num_data = {col: pd.to_numeric(self.data[col], errors='raise').astype(float) for col in self.num_cols}
        self.num_min = {col: float(self.num_data[col].min()) for col in self.num_cols}
        self.num_range = {
            col: (float(self.num_data[col].max()) - self.num_min[col]) or 1.0 for col in self.num_cols
        }

        # per-column max cell length; each column is padded to its own width
        self.col_max_lens = self._get_col_max_lens()
        # start offset of every column's slice within a concatenated sample
        self.col_offsets = list(accumulate([0] + self.col_max_lens))
        self.sample_len = self.col_offsets[-1]
        # (sample_len,) True at the single slot of every numerical column
        self.num_pos = [is_num for is_num, w in zip(self.is_num_col, self.col_max_lens) for _ in range(w)]
        self.has_num = any(self.is_num_col)

        self.char2id = self._load_or_build_tokenizer()
        self.pad_id = self.char2id[PAD_TOKEN]
        self.id2char = {idx: ch for ch, idx in self.char2id.items()}

    def _get_col_max_lens(self):
        col_max_lens = []
        for col, is_num in zip(self.data.columns, self.is_num_col):
            # a numerical cell is a single value, held in one slot
            if is_num:
                col_max_lens.append(1)
                continue
            col_max_len = self.data[col].dropna().map(len).max()
            # all-NaN columns were dropped above, so every remaining column has
            # at least one non-NaN cell and a well-defined positive max length
            assert pd.notna(col_max_len) and col_max_len > 0, \
                f'column {col!r} has no non-empty cell to size its padding'
            col_max_lens.append(int(col_max_len))
        return col_max_lens

    def _load_or_build_tokenizer(self):
        if not self.rebuild_tokenizer and os.path.exists(self.tokenizer_path):
            with open(self.tokenizer_path, 'r') as f:
                return json.load(f)

        chars = set()
        # numerical columns are not tokenized, so their chars stay out of the vocab
        for col in self.data.columns.drop(self.num_cols):
            for value in self.data[col].dropna():
                chars.update(value)

        # [PAD] is id 0, remaining chars get sorted ids so the vocab is deterministic
        char2id = {PAD_TOKEN: 0}
        for idx, ch in enumerate(sorted(chars), start=1):
            char2id[ch] = idx

        os.makedirs(os.path.dirname(self.tokenizer_path), exist_ok=True)
        with open(self.tokenizer_path, 'w') as f:
            json.dump(char2id, f, indent=4)

        return char2id

    def _encode_cell(self, value, max_len):
        ids = [self.char2id[ch] for ch in value]
        n_pad = max_len - len(ids)
        mask = [True] * len(ids) + [False] * n_pad
        ids = ids + [self.pad_id] * n_pad
        return ids, mask

    def _decode_cell(self, ids):
        n = len(ids)
        for i, tok in enumerate(ids):
            if tok == self.pad_id:
                n = i
                break
        return ''.join(self.id2char[i] for i in ids[:n])

    @staticmethod
    def _pick_domain(cands, domain, dirty):
        """
        cands: (n_samples, n_rows) decoded strings of one column; domain: its
        distinct non-NaN dirty values, most frequent first; dirty: (n_rows,)
        dirty values, NaN as ''. Snaps every sample of every cell to the domain
        value with the highest fuzz.ratio (2*LCS / total length, in [0, 100])
        to it, then majority-votes the snapped values of each cell. A tie in
        either step goes to the dirty value if it is among the tied values,
        else to the most frequent of them. Returns the voted values (n_rows,)
        and how many samples agree on each of them (n_rows,), in 1..n_samples.
        """
        n_samples, n_rows = len(cands), len(dirty)
        dom_idx = {v: i for i, v in enumerate(domain)}
        # domain index of each dirty value, -1 for NaN (never a candidate)
        dirty_idx = np.array([dom_idx.get(d, -1) for d in dirty])

        # score each distinct predicted string of the whole column only once
        codes, uniq = pd.factorize(np.asarray(cands, dtype=object).ravel())
        codes = codes.reshape(n_samples, n_rows)
        # best domain index and its score of each distinct string; fuzz.ratio is 100 only
        # for identical strings, so a string already in the domain is its own unique best
        # and only the others are scored against the domain
        uniq_best = np.array([dom_idx.get(u, -1) for u in uniq], dtype=np.int64)
        uniq_max = np.full(len(uniq), 100, dtype=np.float32)
        todo = np.flatnonzero(uniq_best < 0)
        # the (n_domain, chunk) similarity matrix holds up to DECODE_SCORE_ELEMS elements
        chunk = max(1, DECODE_SCORE_ELEMS // len(domain))
        for st in range(0, len(todo), chunk):
            sel = todo[st : st + chunk]
            # (n_domain, len(sel))
            sim = cdist(domain, [uniq[i] for i in sel], scorer=fuzz.ratio, dtype=np.float32, workers=-1)
            # snap: domain is most-frequent first, so argmax already breaks ties by frequency
            uniq_best[sel] = sim.argmax(axis=0)
            uniq_max[sel] = sim.max(axis=0)

        # (n_samples, n_rows) domain index each sample snaps to
        snapped = uniq_best[codes]
        # a tie with the dirty value goes to it: score the samples of the cells with a
        # dirty value that did not snap to it against that value
        si, ri = np.nonzero((dirty_idx >= 0) & (snapped != dirty_idx))
        if len(si):
            # same float32 scores as the cdist above, so the comparison with the max is exact
            dirty_sim = cpdist(
                [dirty[r] for r in ri], list(uniq[codes[si, ri]]), scorer=fuzz.ratio, dtype=np.float32, workers=-1
            )
            tie = dirty_sim == uniq_max[codes[si, ri]]
            snapped[si[tie], ri[tie]] = dirty_idx[ri[tie]]

        best, agree = TabularCharDataset._vote(snapped, dirty_idx, len(domain))
        return [domain[i] for i in best], agree

    @staticmethod
    def _pick_domain_num(cands, domain, dirty):
        """
        Numerical counterpart of _pick_domain. cands: (n_samples, n_rows)
        predicted floats of one column; domain: its distinct non-NaN dirty
        values (strings), most frequent first; dirty: (n_rows,) dirty values,
        NaN as ''. Snaps every sample of every cell to the domain value with the
        smallest absolute difference to it, then majority-votes the snapped
        values of each cell; ties are broken as in _pick_domain. Returns the
        voted values (n_rows,), as their domain strings, and how many samples
        agree on each of them (n_rows,).
        """
        cands = np.asarray(cands, dtype=np.float64)
        n_samples, n_rows = cands.shape
        dom_vals = np.array([float(v) for v in domain], dtype=np.float64)
        dom_idx = {v: i for i, v in enumerate(domain)}
        # domain index of each dirty value, -1 for NaN (never a candidate)
        dirty_idx = np.array([dom_idx.get(d, -1) for d in dirty])

        snapped = np.empty((n_samples, n_rows), dtype=np.int64)
        min_dist = np.empty((n_samples, n_rows), dtype=np.float64)
        # the (n_samples, chunk, n_domain) distance array holds up to DECODE_SCORE_ELEMS elements
        chunk = max(1, DECODE_SCORE_ELEMS // (n_samples * len(domain)))
        for st in range(0, n_rows, chunk):
            dist = np.abs(cands[:, st : st + chunk, None] - dom_vals)
            # snap: domain is most-frequent first, so argmin already breaks ties by frequency
            snapped[:, st : st + chunk] = dist.argmin(axis=-1)
            min_dist[:, st : st + chunk] = dist.min(axis=-1)

        # a tie with the dirty value goes to it; same float64 expression as above, so the
        # comparison with the min is exact
        has_dirty = dirty_idx >= 0
        dirty_dist = np.abs(cands - dom_vals[np.where(has_dirty, dirty_idx, 0)])
        tie = has_dirty & (dirty_dist == min_dist)
        snapped = np.where(tie, dirty_idx, snapped)

        best, agree = TabularCharDataset._vote(snapped, dirty_idx, len(domain))
        return [domain[i] for i in best], agree

    @staticmethod
    def _vote(snapped, dirty_idx, n_domain):
        """
        snapped: (n_samples, n_rows) domain index each sample snaps to;
        dirty_idx: (n_rows,) domain index of each dirty value, -1 for NaN.
        Majority-votes the snapped values of each cell; a tie goes to the dirty
        value if it is among the top-voted values, else to the most frequent of
        them (the smallest index). Returns the voted domain indices (n_rows,)
        and how many samples agree on each of them (n_rows,).
        """
        # vote: (n_samples, n_rows) how many samples of the cell share each sample's value
        votes = (snapped[:, None, :] == snapped[None, :, :]).sum(axis=1)
        top = votes == votes.max(axis=0)
        # among the top-voted values the smallest index is the most frequent
        best = np.where(top, snapped, n_domain).min(axis=0)
        dirty_top = ((snapped == dirty_idx) & top).any(axis=0)
        best = np.where(dirty_top, dirty_idx, best)
        return best, (snapped == best).sum(axis=0)

    def __len__(self):
        # the __getitem__ wraps idx around, so the length here is flexible
        return len(self.data) if self.length is None else self.length

    def __getitem__(self, idx):
        # len may exceed the actual row count, so wrap the index around
        idx = idx % len(self.data)
        row = self.data.iloc[idx]

        sample_ids = []
        sample_mask = []
        sample_num = []
        for col, value, max_len, is_num in zip(self.data.columns, row, self.col_max_lens, self.is_num_col):
            if is_num:
                # one slot: [PAD] id, valid unless NaN, the normalized value in num_vals
                num = self.num_data[col].iat[idx]
                sample_ids.append(self.pad_id)
                sample_mask.append(not pd.isna(num))
                sample_num.append(0.0 if pd.isna(num) else (num - self.num_min[col]) / self.num_range[col])
                continue
            sample_num.extend([0.0] * max_len)
            if pd.isna(value):
                sample_ids.extend([self.pad_id] * max_len)
                sample_mask.extend([False] * max_len)
            else:
                ids, mask = self._encode_cell(value, max_len)
                sample_ids.extend(ids)
                sample_mask.extend(mask)

        return {
            'char_ids': torch.tensor(sample_ids, dtype=torch.long),
            'char_mask': torch.tensor(sample_mask, dtype=torch.bool),
            'num_vals': torch.tensor(sample_num, dtype=torch.float32),
        }

    def decode(self, pred_ids, vote_threshold=1, pred_num=None):
        """
        pred_ids: (n_samples, n_rows, sample_len) on cpu -- the argmaxed char
        ids of each sample. For every sample, slice each column's fixed-width
        span, drop the run of [PAD] ids trailing at the end of each cell (a
        fully-padded cell thus decodes to ''), and join what remains. Each cell
        then snaps each decoded sample to the value of its column's domain (the
        distinct non-NaN dirty values) with the highest fuzz.ratio to it and
        takes the snapped value most samples agree on (see _pick_domain), so a
        repaired value is always one already in the column.
        The voted value is accepted only if at least vote_threshold samples
        agree on it, else the cell keeps its dirty value (threshold 1 always
        accepts the vote); returns the repaired dataframe.
        pred_num: (n_samples, n_rows, n_num) on cpu, the predicted normalized
        values at the num_pos slots, one per numerical column in column order
        (required when there are numerical columns); they are de-normalized
        and snapped by _pick_domain_num.
        """
        cols = self.data.columns
        offsets = self.col_offsets

        # {col: (n_rows,) repaired values}
        out = {}
        if self.has_num:
            assert pred_num is not None, 'pred_num is required when there are numerical columns'
            pred_num = np.asarray(pred_num, dtype=np.float64)
        for ci, col in enumerate(cols):
            start, end = offsets[ci], offsets[ci + 1]
            # most frequent first; Counter keeps first-seen order among equal counts
            domain = [v for v, _ in Counter(self.data[col].dropna()).most_common()]
            dirty = self.data[col].fillna('').tolist()
            if self.is_num_col[ci]:
                # (n_samples, n_rows) de-normalized predicted values
                ni = self.num_cols.index(col)
                cands = pred_num[:, :, ni] * self.num_range[col] + self.num_min[col]
                voted, agree = self._pick_domain_num(cands, domain, dirty)
            else:
                # (n_samples, n_rows) decoded strings
                cands = [[self._decode_cell(row_ids) for row_ids in s_ids[:, start:end].tolist()] for s_ids in pred_ids]
                voted, agree = self._pick_domain(cands, domain, dirty)
            voted = np.asarray(voted, dtype=object)
            dirty_vals = self.data[col].to_numpy(dtype=object)
            out[col] = np.where(agree >= vote_threshold, voted, dirty_vals)

        # all-NaN columns were dropped from self.data; re-add them (as NA) in
        # the original order so the repaired csv lines up with the dirty one
        orig_cols = pd.read_csv(self.csv_file, dtype='string', nrows=0).columns.tolist()
        return pd.DataFrame(out, columns=cols).reindex(columns=orig_cols)
