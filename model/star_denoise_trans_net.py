import math
from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn

from model.attention_impl import StaticMask, get_attn_impl, no_key_queries


class TimestepEmbedding(nn.Module):
    """
    Sinusoidal embedding of the (integer) diffusion timestep followed by a
    small MLP, producing a (batch, d_model) vector to be broadcast over the
    sequence.
    """

    def __init__(self, d_model, dim_feedforward=None):
        super().__init__()
        assert d_model % 2 == 0, 'TimestepEmbedding needs an even d_model'
        self.d_model = d_model
        dim_feedforward = dim_feedforward or d_model * 4
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, t):
        # t: (batch,), integer or float timesteps
        half = self.d_model // 2
        div_term = torch.exp(torch.arange(half, device=t.device) * (-math.log(10000.0) / half))
        args = t.float().unsqueeze(1) * div_term.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.0, attn_impl='sdpa'):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_k = d_model // n_head

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_out = nn.Linear(d_model, d_model)

        self.dropout_p = dropout
        self.attend = get_attn_impl(attn_impl, dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        # x: (batch, seq_len, d_model)
        # attn_mask: StaticMask over (seq_len, seq_len), shared across the batch
        # key_padding_mask: (batch, seq_len), True marks a position to exclude (e.g. [PAD])
        bs, seq_len, _ = x.shape

        q = self.w_q(x).view(bs, seq_len, self.n_head, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(bs, seq_len, self.n_head, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(bs, seq_len, self.n_head, self.d_k).transpose(1, 2)

        out = self.attend(
            q,
            k,
            v,
            mask=attn_mask,
            key_padding_mask=key_padding_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(bs, seq_len, -1)
        return self.w_out(out)


class FieldGate(nn.Module):
    """
    Field-level, gumbel-sigmoid log-prior gate shared by every cross-attention
    layer of an encoder stack: one (n_field, n_field) parameter for the whole
    stack, so a query field attends to the same set of key fields regardless
    of which layer is doing the attending (and, as always, shared across
    heads too). gumbel_temp <= 0 disables the gate entirely. gate_init_logit is
    the initial value of every selection logit.
    """

    def __init__(self, n_field, gumbel_temp=1.0, gate_init_logit=0.0):
        super().__init__()
        self.n_field = n_field
        self.gumbel_temp = gumbel_temp
        self.gate_enabled = gumbel_temp > 0
        if self.gate_enabled:
            # sigmoid(0) = 0.5 → all field pairs half-on initially (a larger init logit
            # starts them more open); an L1 penalty applied elsewhere (on .gate) drives sparsity.
            self.selection_logits = nn.Parameter(torch.full((n_field, n_field), float(gate_init_logit)))

    def forward(self):
        # returns (n_field, n_field) additive log-prior, or None if disabled;
        # called once per encoder forward pass and reused by every layer
        if not self.gate_enabled:
            return None

        # Diagonal mask so a field is never gated onto itself; applied once so the
        # gate and its L1 penalty naturally exclude self-connections.
        diag_mask = torch.eye(self.n_field, dtype=torch.bool, device=self.selection_logits.device)
        sel_logits_masked = self.selection_logits.masked_fill(diag_mask, float('-inf'))

        # Gumbel-sigmoid log-prior: add Gumbel(0,1) noise during training; clean sigmoid at eval.
        # Hard threshold at 0.5 — field pairs below it are fully blocked (log_prior → -inf).
        if self.training:
            u = torch.rand_like(sel_logits_masked).clamp(1e-8, 1 - 1e-8)
            logistic_noise = u.log() - (1 - u).log()  # G1 - G2 where G1, G2 ~ Gumbel(0,1)
            gumbel_sig = torch.sigmoid((sel_logits_masked + logistic_noise) / self.gumbel_temp)
        else:
            gumbel_sig = torch.sigmoid(sel_logits_masked / self.gumbel_temp)
        hard_gate = torch.where(gumbel_sig < 0.5, torch.zeros_like(gumbel_sig), gumbel_sig)
        log_prior_field = torch.log(hard_gate)  # (n_field, n_field); 0 entries become -inf

        # Gate: sigmoid of masked logits → diagonal is 0, not counted in L1.
        self.gate = torch.sigmoid(sel_logits_masked)

        return log_prior_field


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, kv_dim, n_head, dropout=0.0, attn_impl='sdpa', null_enabled=False):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_k = d_model // n_head

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(kv_dim, d_model)
        self.w_v = nn.Linear(kv_dim, d_model)
        self.w_out = nn.Linear(d_model, d_model)

        self.dropout_p = dropout
        self.attend = get_attn_impl(attn_impl, dropout)

        # classifier-free guidance: a learned stand-in for the weighted value sum of a query
        # that has no condition (see forward); only created when enabled, so checkpoints of
        # non-CFG models keep their state_dict keys
        self.null_value = nn.Parameter(torch.empty(d_model).normal_(0.0, 0.015)) if null_enabled else None

    def forward(self, query, key_value, attn_mask=None, key_padding_mask=None, log_prior=None, null_query_mask=None):
        # query: (batch, len_q, d_model)
        # key_value: (batch, len_k, kv_dim)
        # attn_mask: StaticMask over (len_q, len_k), shared across the batch
        # key_padding_mask: (batch, len_k), True marks a key position to exclude (e.g. [PAD])
        # log_prior: (len_q, len_k) additive bias (e.g. a FieldGate's output already
        #            expanded to char positions), shared across batch and heads
        # null_query_mask: (batch | 1, len_q) bool or None, True marks a query with no condition
        #                  (see null_value)
        bs, len_q, _ = query.shape
        len_k = key_value.shape[1]

        q = self.w_q(query).view(bs, len_q, self.n_head, self.d_k).transpose(1, 2)
        k = self.w_k(key_value).view(bs, len_k, self.n_head, self.d_k).transpose(1, 2)
        v = self.w_v(key_value).view(bs, len_k, self.n_head, self.d_k).transpose(1, 2)

        out = self.attend(
            q,
            k,
            v,
            mask=attn_mask,
            key_padding_mask=key_padding_mask,
            log_prior=log_prior,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(bs, len_q, -1)
        if null_query_mask is not None:
            # unconditional queries take null_value (all heads at once) in place of their
            # weighted value sum, so it is still mapped by w_out like any other output
            out = torch.where(null_query_mask[..., None], self.null_value.to(out.dtype), out)
        out = self.w_out(out)

        return out


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, dim_feedforward=None, dropout=0.0):
        super().__init__()
        dim_feedforward = dim_feedforward or d_model * 4
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, x):
        return self.net(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_head, dim_feedforward, dropout=0.0, attn_impl='sdpa'):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_head, dropout=dropout, attn_impl=attn_impl)
        self.ff = PositionwiseFeedForward(d_model, dim_feedforward, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        attn_out = self.self_attn(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout1(attn_out))

        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout2(ff_out))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, n_head, dim_feedforward, n_layers, dropout=0.0, attn_impl='sdpa'):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(d_model, n_head, dim_feedforward, dropout=dropout, attn_impl=attn_impl)
                for _ in range(n_layers)
            ]
        )

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return x


class NoisyTransformerEncoderLayer(nn.Module):
    """
    Self-attention (within a column) -> cross-attention (to the rest of the
    row's char encoding) -> feed-forward, each wrapped with a residual +
    LayerNorm. The whole row is one sequence of length sample_len; the
    self/cross split is done entirely with attention masks.
    """

    def __init__(self, d_model, kv_dim, n_head, dim_feedforward, dropout=0.0, attn_impl='sdpa', null_enabled=False):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_head, dropout=dropout, attn_impl=attn_impl)
        self.cross_attn = MultiHeadCrossAttention(
            d_model, kv_dim, n_head, dropout=dropout, attn_impl=attn_impl, null_enabled=null_enabled
        )
        self.ff = PositionwiseFeedForward(d_model, dim_feedforward, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x,
        self_attn_mask,
        self_key_padding_mask,
        cross_kv,
        cross_attn_mask,
        cross_key_padding_mask,
        cross_log_prior,
        cross_null_query_mask=None,
    ):
        # x: (bs, sample_len, d_model)
        # cross_log_prior: (sample_len, sample_len) field-gate bias, or None; computed
        # once per forward pass by the encoder and shared unchanged across all its layers
        # cross_null_query_mask: (bs | 1, sample_len) bool or None, likewise computed once
        # by the encoder; True marks a query that takes the layer's null_value
        attn_out = self.self_attn(x, attn_mask=self_attn_mask, key_padding_mask=self_key_padding_mask)
        x = self.norm1(x + self.dropout1(attn_out))

        cross_out = self.cross_attn(
            x,
            cross_kv,
            attn_mask=cross_attn_mask,
            key_padding_mask=cross_key_padding_mask,
            log_prior=cross_log_prior,
            null_query_mask=cross_null_query_mask,
        )
        x = self.norm2(x + self.dropout2(cross_out))

        ff_out = self.ff(x)
        x = self.norm3(x + self.dropout3(ff_out))
        return x


class NoisyTransformerEncoder(nn.Module):
    def __init__(
        self,
        d_model,
        kv_dim,
        n_head,
        dim_feedforward,
        n_layers,
        n_field,
        dropout=0.0,
        gumbel_temp=1.0,
        gate_init_logit=0.0,
        attn_impl='sdpa',
        null_enabled=False,
    ):
        super().__init__()
        self.null_enabled = null_enabled
        # one gate for the whole stack: every layer's cross-attention adds the same
        # field-to-field bias, so a field attends to the same other fields at every layer
        self.field_gate = FieldGate(n_field, gumbel_temp=gumbel_temp, gate_init_logit=gate_init_logit)
        self.layers = nn.ModuleList(
            [
                NoisyTransformerEncoderLayer(
                    d_model,
                    kv_dim,
                    n_head,
                    dim_feedforward,
                    dropout=dropout,
                    attn_impl=attn_impl,
                    null_enabled=null_enabled,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(
        self,
        x,
        self_attn_mask,
        self_key_padding_mask,
        cross_kv,
        cross_attn_mask,
        cross_key_padding_mask,
        col_ids,
        null_cond_mask=None,
    ):
        # null_cond_mask: (bs,) bool or None, True drops that row's whole condition (CFG)
        log_prior_field = self.field_gate()  # (n_field, n_field) or None; one sample for the whole pass
        if log_prior_field is not None:
            # broadcast the field-level gate to char positions once, reused by every layer
            cross_log_prior = log_prior_field[col_ids][:, col_ids]  # (sample_len, sample_len)
        else:
            cross_log_prior = None

        cross_null_query_mask = None
        if self.null_enabled:
            # a query sees no condition when its row's whole condition is dropped (CFG) or
            # every key is masked (layout, padding / NaN, a closed gate); all of them take the
            # learned null_value of each layer instead of a zero weighted value sum
            cross_null_query_mask = no_key_queries(cross_attn_mask, cross_key_padding_mask, cross_log_prior)
            if null_cond_mask is not None:
                cross_null_query_mask = cross_null_query_mask | null_cond_mask[:, None]
        else:
            assert null_cond_mask is None, 'null_cond_mask needs a model built with cfg_enabled=True'

        for layer in self.layers:
            x = layer(
                x,
                self_attn_mask,
                self_key_padding_mask,
                cross_kv,
                cross_attn_mask,
                cross_key_padding_mask,
                cross_log_prior,
                cross_null_query_mask,
            )
        return x


class CharTransformerEncoder(nn.Module):
    """
    Encodes every cell's character sequence with self-attention restricted to
    the column that cell belongs to (``same_col_mask``), so cells are still
    attended to independently even though the row is now one flat sequence of
    length ``sample_len``. A learned per-column embedding gives each column its
    own identity; [PAD] positions (from the dataset's char_mask) are excluded
    from attention.

    An auxiliary masked-language-model signal, mirroring BERT's pretraining
    task, is folded into the same forward pass: while training, a random
    subset of the non-[PAD] positions is selected, and per the usual BERT
    80/10/10 split each selected position's char embedding is replaced by a
    learned [MASK] token (80%), left as the original char (10%), or replaced
    by a random other valid char (10%) before encoding; a linear head then
    predicts the *original* char id at every selected position from the
    (shared) encoder output. This means the encoding handed to the
    cross-attention (used elsewhere as conditioning) is occasionally built
    from corrupted input during training; masking is a no-op in eval mode.
    ``mlm_mask_prob <= 0`` disables the mechanism entirely (no mask/head
    parameters created).

    With ``has_num``, the single slot of each numerical column is embedded as
    its normalized value times a learned per-column vector (``num_embedding``)
    instead of a char embedding; those slots are never MLM-masked.
    """

    def __init__(
        self,
        vocab_size,
        pad_id,
        n_cols,
        max_col_len,
        d_model,
        n_head,
        dim_feedforward,
        n_layers,
        dropout=0.0,
        mlm_mask_prob=0.15,
        attn_impl='sdpa',
        has_num=False,
    ):
        super().__init__()

        if mlm_mask_prob > 0:
            assert n_layers > 0, (
                'mlm_mask_prob > 0 requires n_layers > 0 (with no layers, masked positions never see self-attention and the MLM head degenerates to predicting from the [MASK] embedding alone)'
            )

        self.char_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.col_embedding = nn.Embedding(n_cols, d_model)
        self.pos_embedding = nn.Embedding(max_col_len, d_model)
        # only created with numerical columns, so a char-only model keeps its params
        self.has_num = has_num
        if has_num:
            self.num_embedding = nn.Embedding(n_cols, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)
        self.encoder = TransformerEncoder(
            d_model, n_head, dim_feedforward, n_layers, dropout=dropout, attn_impl=attn_impl
        )

        self.mlm_mask_prob = mlm_mask_prob
        self.mlm_enabled = mlm_mask_prob > 0
        if self.mlm_enabled:
            # a single [MASK] token id, embedded like any other (same default
            # init as char/col/pos_embedding above)
            self.mask_embedding = nn.Embedding(1, d_model)
            self.mlm_head = nn.Linear(d_model, vocab_size)

        # populated on every forward pass where masking actually fires (training
        # and mlm_enabled); read by mlm_loss() to compute the auxiliary loss,
        # mirroring how FieldGate exposes `.gate` for its L1 penalty
        self.last_mlm_logits = None
        self.last_mlm_mask = None

    def forward(self, char_ids, char_mask, within_col_mask, col_pos_ids, col_ids, num_pos=None, num_vals=None):
        # char_ids, char_mask: (batch_size, sample_len)
        # within_col_mask: StaticMask letting a position attend only to its own column
        # col_pos_ids: (sample_len,), within-column position of each slot (restarts at 0 per column)
        # col_ids: (sample_len,), which column each slot belongs to
        # num_pos: (sample_len,) bool, the numerical slots; num_vals: (batch_size, sample_len)
        #          normalized values at them (both only with has_num)
        char_emb = self.char_embedding(char_ids)
        if self.has_num:
            num_emb = num_vals.unsqueeze(-1) * self.num_embedding(col_ids)
            char_emb = torch.where(num_pos.unsqueeze(-1), num_emb, char_emb)

        if self.training and self.mlm_enabled:
            mlm_mask = (torch.rand(char_mask.shape, device=char_mask.device) < self.mlm_mask_prob) & char_mask
            if self.has_num:
                mlm_mask = mlm_mask & ~num_pos

            # BERT-style 80/10/10 corruption of the selected positions: 80% get
            # the [MASK] token, 10% keep their original char, 10% get a random
            # other valid (non-[PAD]) char. The prediction target (mlm_mask) is
            # unaffected by which of the three happens.
            corrupt_roll = torch.rand(char_mask.shape, device=char_mask.device)
            use_mask_token = mlm_mask & (corrupt_roll < 0.8)
            use_random_token = mlm_mask & (corrupt_roll >= 0.9)

            mask_vec = self.mask_embedding.weight[0]
            char_emb = torch.where(use_mask_token.unsqueeze(-1), mask_vec, char_emb)

            n_random = int(use_random_token.sum())
            if n_random > 0:
                # embed only the n_random selected positions instead of the whole
                # batch, since at most ~1.5% of positions (10% of a 15% mask_prob)
                # take this branch
                vocab_size, pad_id = self.char_embedding.num_embeddings, self.char_embedding.padding_idx
                random_ids = torch.randint(0, vocab_size - 1, (n_random,), device=char_ids.device)
                random_ids = torch.where(random_ids >= pad_id, random_ids + 1, random_ids)
                char_emb = char_emb.masked_scatter(use_random_token.unsqueeze(-1), self.char_embedding(random_ids))
        else:
            mlm_mask = None

        x = char_emb + self.col_embedding(col_ids) + self.pos_embedding(col_pos_ids)
        x = self.input_dropout(self.input_norm(x))
        x = self.encoder(x, attn_mask=within_col_mask, key_padding_mask=~char_mask)

        self.last_mlm_mask = mlm_mask
        # run the head on just the masked rows, not the whole (bs, sample_len)
        # grid -- only they're ever used by mlm_loss
        self.last_mlm_logits = self.mlm_head(x[mlm_mask]) if mlm_mask is not None else None

        return x  # (batch_size, sample_len, d_model)

    def mlm_loss(self, char_ids):
        # cross-entropy over the positions masked in the most recent forward
        # pass only; zero if masking is disabled, in eval mode, or happened to
        # mask nothing this batch
        if self.last_mlm_logits is None or self.last_mlm_logits.shape[0] == 0:
            return torch.zeros((), device=char_ids.device)
        targets = char_ids[self.last_mlm_mask]
        return F.cross_entropy(self.last_mlm_logits, targets)


class NoisyCharTransformerEncoder(nn.Module):
    """
    Same idea as CharTransformerEncoder, but the input is already a
    continuous representation (one-hot char encoding plus Gaussian noise,
    built outside this module) rather than integer ids. A linear layer
    projects it into d_model, then each layer runs self-attention within a
    column (``same_col_mask``), cross-attention to the CharTransformerEncoder's
    output for every *other* column in the row (a column never attends to its
    own char encoding), and a feed-forward block. A learned per-column
    embedding gives each column its own identity; [PAD] positions (from
    char_mask) are excluded from the cross-attention. Before the final
    projection back to the original (vocab_size) dimension, a linear +
    activation + LayerNorm block transforms the encoder output.

    With ``has_num``, the single slot of each numerical column carries a
    scalar in channel 0 of the noised input: it is projected by its own
    Linear(1, d_model) instead of input_proj, and its prediction comes from a
    Linear(d_model, 1) head into channel 0 (the other channels output 0).
    """

    def __init__(
        self,
        vocab_size,
        n_cols,
        max_col_len,
        d_model,
        n_head,
        dim_feedforward,
        n_layers,
        dropout=0.0,
        gumbel_temp=1.0,
        gate_init_logit=0.0,
        attn_impl='sdpa',
        null_enabled=False,
        has_num=False,
    ):
        super().__init__()

        self.input_proj = nn.Linear(vocab_size, d_model)
        # only created with numerical columns, so a char-only model keeps its params
        self.has_num = has_num
        if has_num:
            self.num_input_proj = nn.Linear(1, d_model)
            self.num_output_proj = nn.Linear(d_model, 1)
        self.col_embedding = nn.Embedding(n_cols, d_model)
        self.pos_embedding = nn.Embedding(max_col_len, d_model)
        self.time_embedding = TimestepEmbedding(d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)
        self.encoder = NoisyTransformerEncoder(
            d_model,
            kv_dim=d_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            n_field=n_cols,
            dropout=dropout,
            gumbel_temp=gumbel_temp,
            gate_init_logit=gate_init_logit,
            attn_impl=attn_impl,
            null_enabled=null_enabled,
        )
        self.pre_output = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        noised_onehot,
        char_mask,
        char_enc,
        t,
        within_col_mask,
        other_col_mask,
        col_pos_ids,
        col_ids,
        null_cond_mask=None,
        num_pos=None,
    ):
        # noised_onehot: (batch_size, sample_len, vocab_size)
        # char_mask: (batch_size, sample_len), True marks a valid cross-attention key (non-[PAD])
        # char_enc: (batch_size, sample_len, d_model), output of CharTransformerEncoder
        # t: (batch_size,), diffusion timestep
        # within_col_mask / other_col_mask: StaticMask letting a position attend only to its
        #                                   own column / only to the other columns
        # col_pos_ids: (sample_len,), within-column position of each slot (restarts at 0 per column)
        # col_ids: (sample_len,), which column each slot belongs to
        # null_cond_mask: (batch_size,) bool or None, True drops that row's whole condition (CFG)
        # num_pos: (sample_len,) bool, the numerical slots (only with has_num)
        x = self.input_proj(noised_onehot)
        if self.has_num:
            x = torch.where(num_pos.unsqueeze(-1), self.num_input_proj(noised_onehot[..., :1]), x)
        x = x + self.col_embedding(col_ids) + self.pos_embedding(col_pos_ids)

        # add the timestep embedding to every character position of the row
        t_emb = self.time_embedding(t)  # (bs, d_model)
        x = x + t_emb.unsqueeze(1)
        x = self.input_dropout(self.input_norm(x))

        # cross-attention keys/values: every char in the row, from the char encoder's output
        cross_kv = char_enc
        cross_key_padding_mask = ~char_mask

        # self-attention stays within a column and attends to every position, [PAD]
        # included; cross-attention goes to the *other* columns only
        x = self.encoder(
            x,
            self_attn_mask=within_col_mask,
            self_key_padding_mask=None,
            cross_kv=cross_kv,
            cross_attn_mask=other_col_mask,
            cross_key_padding_mask=cross_key_padding_mask,
            col_ids=col_ids,
            null_cond_mask=null_cond_mask,
        )
        x = self.pre_output(x)
        out = self.output_proj(x)
        if self.has_num:
            num_out = F.pad(self.num_output_proj(x), (0, out.shape[-1] - 1))
            out = torch.where(num_pos.unsqueeze(-1), num_out, out)

        return out  # (batch_size, sample_len, vocab_size)


class StarTransNet(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_id,
        col_offsets,
        d_model,
        n_head,
        char_n_layers,
        noisy_n_layers,
        dropout=0.0,
        gumbel_temp=1.0,
        gate_init_logit=0.0,
        mlm_mask_prob=0.15,
        attn_impl='sdpa',
        cfg_enabled=False,
        num_pos=None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        # 'manual' | 'sdpa' | 'flex', see model.attention_impl
        self.attn_impl = attn_impl

        # col_offsets: the dataset's per-column slice boundaries within a
        # concatenated row, e.g. [0, w0, w0+w1, ..., sample_len]
        n_cols = len(col_offsets) - 1
        same_col_mask, col_pos_ids, col_ids = self._build_col_layout(col_offsets)
        self.sample_len = same_col_mask.size(0)
        max_col_len = max(end - start for start, end in pairwise(col_offsets))
        # move with .to(device); layout is fixed for a dataset, not learned state
        self.register_buffer('same_col_mask', same_col_mask, persistent=False)
        self.register_buffer('col_pos_ids', col_pos_ids, persistent=False)
        self.register_buffer('col_ids', col_ids, persistent=False)
        # num_pos: (sample_len,) bool or None, the single slot of every numerical column
        # (see TabularCharDataset.num_pos); None or all False builds the char-only model
        self.has_num = num_pos is not None and bool(torch.as_tensor(num_pos).any())
        if self.has_num:
            self.register_buffer('num_pos', torch.as_tensor(num_pos, dtype=torch.bool), persistent=False)
        else:
            self.num_pos = None

        self.char_encoder = CharTransformerEncoder(
            vocab_size=vocab_size,
            pad_id=pad_id,
            n_cols=n_cols,
            max_col_len=max_col_len,
            d_model=d_model,
            n_head=n_head,
            dim_feedforward=None,
            n_layers=char_n_layers,
            dropout=dropout,
            mlm_mask_prob=mlm_mask_prob,
            attn_impl=attn_impl,
            has_num=self.has_num,
        )
        self.noisy_char_encoder = NoisyCharTransformerEncoder(
            vocab_size=vocab_size,
            n_cols=n_cols,
            max_col_len=max_col_len,
            d_model=d_model,
            n_head=n_head,
            dim_feedforward=None,
            n_layers=noisy_n_layers,
            dropout=dropout,
            gumbel_temp=gumbel_temp,
            gate_init_logit=gate_init_logit,
            attn_impl=attn_impl,
            null_enabled=cfg_enabled,
            has_num=self.has_num,
        )

        # tie the noisy encoder's output projection to the char encoder's
        # embedding table, as in classic Transformer/BERT weight tying; both
        # are (vocab_size, d_model), which holds since both share d_model
        # self.noisy_char_encoder.output_proj.weight = self.char_encoder.char_embedding.weight

        # classifier-free guidance: every cross-attention layer of the noisy encoder holds a
        # learned null_value for queries without a condition (see MultiHeadCrossAttention)
        self.cfg_enabled = cfg_enabled

        self.initialize_weights()
        self._build_attn_masks()

    def _build_attn_masks(self):
        # attention layouts derived from same_col_mask; rebuilt whenever the module
        # moves (see _apply) since a flex BlockMask is not a buffer and would not
        # follow .to(device) on its own
        with_block_mask = self.attn_impl == 'flex'
        self.within_col_mask = StaticMask(self.same_col_mask, with_block_mask=with_block_mask)
        self.other_col_mask = StaticMask(~self.same_col_mask, with_block_mask=with_block_mask)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self._build_attn_masks()
        return self

    def initialize_weights(self):
        def _bert_init(module):
            # if isinstance(module, (nn.Linear, nn.Embedding)):
            if isinstance(module, (nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.015)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_bert_init)

    @staticmethod
    def _build_col_layout(col_offsets):
        sample_len = int(col_offsets[-1])
        col_ids = torch.zeros(sample_len, dtype=torch.long)
        col_pos_ids = torch.zeros(sample_len, dtype=torch.long)
        for col, (start, end) in enumerate(pairwise(col_offsets)):
            col_ids[start:end] = col
            col_pos_ids[start:end] = torch.arange(end - start)
        # same_col_mask: (sample_len, sample_len), True where two positions share a column
        # col_pos_ids:   (sample_len,), within-column position, restarts at 0 per column
        # col_ids:       (sample_len,), which column each slot belongs to
        return col_ids.unsqueeze(0) == col_ids.unsqueeze(1), col_pos_ids, col_ids

    def forward(self, char_ids, char_mask, noised_onehot, t, null_cond_mask=None, num_vals=None):
        # char_ids, char_mask: (batch_size, sample_len)
        # noised_onehot: (batch_size, sample_len, vocab_size)
        # t: (batch_size,), diffusion timestep
        # null_cond_mask: (batch_size,) bool or None, True drops that row's whole condition:
        #                 every cross-attention layer gives its learned null_value in place
        #                 of the attended condition (classifier-free guidance)
        # num_vals: (batch_size, sample_len) normalized values at the numerical slots (only
        #           with numerical columns; the slots then hold a scalar in channel 0 of
        #           noised_onehot and of the output)
        char_enc = self.char_encoder(
            char_ids, char_mask, self.within_col_mask, self.col_pos_ids, self.col_ids, self.num_pos, num_vals
        )
        return self.noisy_char_encoder(
            noised_onehot,
            char_mask,
            char_enc,
            t,
            self.within_col_mask,
            self.other_col_mask,
            self.col_pos_ids,
            self.col_ids,
            null_cond_mask,
            self.num_pos,
        )
