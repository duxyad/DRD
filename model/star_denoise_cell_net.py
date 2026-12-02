import math
from itertools import pairwise

import torch
from torch import nn

from model.attention_impl import StaticMask, get_attn_impl, no_key_queries


class TimestepEmbedding(nn.Module):
    """
    Sinusoidal embedding of the (integer) diffusion timestep followed by a
    small MLP, producing a (batch, d_model) vector to be broadcast over the
    cells.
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


class FieldGate(nn.Module):
    """
    Field-level, gumbel-sigmoid log-prior gate shared by every cross-attention
    layer of the denoiser stack: one (n_field, n_field) parameter for the whole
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
        # called once per denoiser forward pass and reused by every layer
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
        # key_padding_mask: (batch, len_k), True marks a key position to exclude (e.g. a NaN cell)
        # log_prior: (len_q, len_k) additive bias (e.g. a FieldGate's output), shared
        #            across batch and heads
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


class CellCondEncoder(nn.Module):
    """
    Embeds every dirty cell's whole value as one condition token. The value
    ids are the dataset's global ids (column offset + index in the column's
    vocab), so a single embedding table holds a separate slice of rows per
    column; a NaN cell's id is the padding index. A learned per-column
    embedding gives each column its own identity.
    """

    def __init__(self, onehot_dim, n_cols, d_model, dropout=0.0):
        super().__init__()
        # one extra row for the NaN id (== onehot_dim)
        self.value_embedding = nn.Embedding(onehot_dim + 1, d_model, padding_idx=onehot_dim)
        self.col_embedding = nn.Embedding(n_cols, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)

    def forward(self, value_ids, col_ids):
        # value_ids: (batch_size, n_cols), global value ids
        # col_ids: (n_cols,), 0..n_cols-1
        x = self.value_embedding(value_ids) + self.col_embedding(col_ids)
        return self.input_dropout(self.input_norm(x))  # (batch_size, n_cols, d_model)


class CellDenoiseLayer(nn.Module):
    """
    Cross-attention (to the condition tokens of the row's other cells) ->
    feed-forward, each wrapped with a residual + LayerNorm. A cell is a single
    token, so there is no self-attention.
    """

    def __init__(self, d_model, kv_dim, n_head, dim_feedforward, dropout=0.0, attn_impl='sdpa', null_enabled=False):
        super().__init__()
        self.cross_attn = MultiHeadCrossAttention(
            d_model, kv_dim, n_head, dropout=dropout, attn_impl=attn_impl, null_enabled=null_enabled
        )
        self.ff = PositionwiseFeedForward(d_model, dim_feedforward, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, x, cross_kv, cross_attn_mask, cross_key_padding_mask, cross_log_prior, cross_null_query_mask=None
    ):
        # x: (bs, n_cols, d_model)
        # cross_log_prior: (n_cols, n_cols) field-gate bias, or None; computed once per
        # forward pass by the denoiser and shared unchanged across all its layers
        # cross_null_query_mask: (bs | 1, n_cols) bool or None, likewise computed once by
        # the denoiser; True marks a query that takes the layer's null_value
        cross_out = self.cross_attn(
            x,
            cross_kv,
            attn_mask=cross_attn_mask,
            key_padding_mask=cross_key_padding_mask,
            log_prior=cross_log_prior,
            null_query_mask=cross_null_query_mask,
        )
        x = self.norm1(x + self.dropout1(cross_out))

        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout2(ff_out))
        return x


class CellDenoiser(nn.Module):
    """
    Denoises the row's concatenated per-column onehots (plus Gaussian noise,
    built outside this module). Each column's slice is projected by its own
    linear map into one d_model token per cell; a learned per-column
    embedding and the timestep embedding are added, then each layer runs
    cross-attention to the condition tokens of every *other* cell in the row
    (a cell never attends to its own dirty value; NaN cells are excluded) and
    a feed-forward block. Before the per-column output heads project each
    token back to its column's onehot width, a linear + activation + LayerNorm
    block transforms the output.

    The per-column input/output maps are kept as one (onehot_dim, d_model)
    weight each, applied block-diagonally (``col_block`` zeroes the slices of
    the other columns) in a single matmul, instead of one small Linear per
    column: at these sizes a step is bound by kernel launches, not FLOPs.
    """

    def __init__(
        self,
        col_dims,
        d_model,
        n_head,
        dim_feedforward,
        n_layers,
        dropout=0.0,
        gumbel_temp=1.0,
        gate_init_logit=0.0,
        attn_impl='sdpa',
        null_enabled=False,
    ):
        super().__init__()
        n_cols = len(col_dims)
        self.col_dims = list(col_dims)
        self.null_enabled = null_enabled

        # col_block: (n_cols, onehot_dim), 1 on each column's own slice of the row onehot
        col_block = torch.block_diag(*[torch.ones(1, dim) for dim in col_dims])
        self.register_buffer('col_block', col_block, persistent=False)

        # rows [start:end] of a weight are that column's map; initialized like the
        # Linear layers in StarCellNet.initialize_weights
        self.input_weight = nn.Parameter(torch.empty(sum(col_dims), d_model).normal_(0.0, 0.015))
        self.input_bias = nn.Parameter(torch.zeros(n_cols, d_model))
        self.col_embedding = nn.Embedding(n_cols, d_model)
        self.time_embedding = TimestepEmbedding(d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)

        # one gate for the whole stack: every layer's cross-attention adds the same
        # field-to-field bias, so a field attends to the same other fields at every layer
        self.field_gate = FieldGate(n_cols, gumbel_temp=gumbel_temp, gate_init_logit=gate_init_logit)
        self.layers = nn.ModuleList(
            [
                CellDenoiseLayer(
                    d_model,
                    d_model,
                    n_head,
                    dim_feedforward,
                    dropout=dropout,
                    attn_impl=attn_impl,
                    null_enabled=null_enabled,
                )
                for _ in range(n_layers)
            ]
        )

        self.pre_output = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.output_weight = nn.Parameter(torch.empty(d_model, sum(col_dims)).normal_(0.0, 0.015))
        self.output_bias = nn.Parameter(torch.zeros(sum(col_dims)))

    def forward(self, noised_onehot, cell_mask, cond_enc, t, other_col_mask, col_ids, null_cond_mask=None):
        # noised_onehot: (batch_size, onehot_dim)
        # cell_mask: (batch_size, n_cols), True marks a valid cross-attention key (non-NaN cell)
        # cond_enc: (batch_size, n_cols, d_model), output of CellCondEncoder
        # t: (batch_size,), diffusion timestep
        # other_col_mask: StaticMask letting a cell attend only to the other columns
        # col_ids: (n_cols,), 0..n_cols-1
        # null_cond_mask: (batch_size,) bool or None, True drops that row's whole condition (CFG)
        # (bs, n_cols, onehot_dim) each column's own slice only, then its own map
        x = (noised_onehot.unsqueeze(1) * self.col_block) @ self.input_weight + self.input_bias
        x = x + self.col_embedding(col_ids)

        # add the timestep embedding to every cell of the row
        t_emb = self.time_embedding(t)  # (bs, d_model)
        x = x + t_emb.unsqueeze(1)
        x = self.input_dropout(self.input_norm(x))

        cross_log_prior = self.field_gate()  # (n_cols, n_cols) or None; one sample for the whole pass
        cross_key_padding_mask = ~cell_mask
        cross_null_query_mask = None
        if self.null_enabled:
            # a query sees no condition when its row's whole condition is dropped (CFG) or
            # every key is masked (layout, padding / NaN, a closed gate); all of them take the
            # learned null_value of each layer instead of a zero weighted value sum
            cross_null_query_mask = no_key_queries(other_col_mask, cross_key_padding_mask, cross_log_prior)
            if null_cond_mask is not None:
                cross_null_query_mask = cross_null_query_mask | null_cond_mask[:, None]
        else:
            assert null_cond_mask is None, 'null_cond_mask needs a model built with cfg_enabled=True'
        for layer in self.layers:
            x = layer(x, cond_enc, other_col_mask, cross_key_padding_mask, cross_log_prior, cross_null_query_mask)

        x = self.pre_output(x)
        # every token through the whole output map, then each column keeps only its own slice
        x = ((x @ self.output_weight) * self.col_block).sum(dim=1) + self.output_bias

        return x  # (batch_size, onehot_dim)


class StarCellNet(nn.Module):
    def __init__(
        self,
        col_offsets,
        d_model,
        n_head,
        noisy_n_layers,
        dropout=0.0,
        gumbel_temp=1.0,
        gate_init_logit=0.0,
        attn_impl='sdpa',
        cfg_enabled=False,
    ):
        super().__init__()
        # col_offsets: the dataset's per-column slice boundaries within a
        # concatenated row onehot, e.g. [0, n0, n0+n1, ..., onehot_dim]
        col_dims = [end - start for start, end in pairwise(col_offsets)]
        n_cols = len(col_dims)
        self.onehot_dim = int(col_offsets[-1])
        # 'manual' | 'sdpa' | 'flex', see model.attention_impl
        self.attn_impl = attn_impl

        # move with .to(device); layout is fixed for a dataset, not learned state
        self.register_buffer('col_ids', torch.arange(n_cols), persistent=False)
        self.register_buffer('same_col_mask', torch.eye(n_cols, dtype=torch.bool), persistent=False)

        self.cond_encoder = CellCondEncoder(
            onehot_dim=self.onehot_dim,
            n_cols=n_cols,
            d_model=d_model,
            dropout=dropout,
        )
        self.denoiser = CellDenoiser(
            col_dims=col_dims,
            d_model=d_model,
            n_head=n_head,
            dim_feedforward=None,
            n_layers=noisy_n_layers,
            dropout=dropout,
            gumbel_temp=gumbel_temp,
            gate_init_logit=gate_init_logit,
            attn_impl=attn_impl,
            null_enabled=cfg_enabled,
        )

        # classifier-free guidance: every cross-attention layer of the denoiser holds a
        # learned null_value for queries without a condition (see MultiHeadCrossAttention)
        self.cfg_enabled = cfg_enabled

        self.initialize_weights()
        self._build_attn_masks()

    def _build_attn_masks(self):
        # attention layout derived from same_col_mask; rebuilt whenever the module
        # moves (see _apply) since a flex BlockMask is not a buffer and would not
        # follow .to(device) on its own
        self.other_col_mask = StaticMask(~self.same_col_mask, with_block_mask=self.attn_impl == 'flex')

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self._build_attn_masks()
        return self

    def initialize_weights(self):
        def _bert_init(module):
            if isinstance(module, (nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.015)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_bert_init)

    def forward(self, value_ids, cell_mask, noised_onehot, t, null_cond_mask=None):
        # value_ids, cell_mask: (batch_size, n_cols)
        # noised_onehot: (batch_size, onehot_dim)
        # t: (batch_size,), diffusion timestep
        # null_cond_mask: (batch_size,) bool or None, True drops that row's whole condition:
        #                 every cross-attention layer gives its learned null_value in place
        #                 of the attended condition (classifier-free guidance)
        cond_enc = self.cond_encoder(value_ids, self.col_ids)
        return self.denoiser(
            noised_onehot, cell_mask, cond_enc, t, self.other_col_mask, self.col_ids, null_cond_mask
        )
