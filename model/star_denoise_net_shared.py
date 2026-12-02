import math

import torch
import torch.nn.functional as F
from torch import nn


class AttentionBlock(nn.Module):
    def __init__(
        self,
        n_q_field,
        n_k_field,
        n_head,
        dim_field,
        dropout=0.0,
        track_pattern=False,
        gumbel_temp=1.0,
    ):
        super().__init__()

        # number of fields to be repaired (queries)
        self.n_q_field = n_q_field
        # number of fields to attend over (keys/values);
        # equals n_q_field unless external-knowledge columns are appended
        self.n_k_field = n_k_field
        self.n_head = n_head
        assert dim_field % n_head == 0
        self.d_k = dim_field // n_head
        # value dim matches key dim
        self.d_v = self.d_k

        self.scale = self.d_k**0.5

        # Learnable query embedding — one per query field, shared across samples
        self.feature_net_q = nn.Parameter(torch.randn(self.n_q_field, self.n_head * self.d_k))
        self.w_k = nn.Linear(dim_field, self.n_head * self.d_k, bias=False)
        self.w_v = nn.Linear(dim_field, self.n_head * self.d_k, bias=False)

        # Shared-across-heads log-prior parameter.
        # sigmoid(0) = 0.5 → all positions half-on initially; L1 penalty drives sparsity.
        self.selection_logits = nn.Parameter(torch.zeros(self.n_q_field, self.n_k_field))
        # self.selection_logits = nn.Parameter(torch.full((self.n_q_field, self.n_k_field), 3.0))

        # LayerNorm after projection stabilises the output scale when some key positions
        # are masked (NaN inputs), which would otherwise leave the aggregated value skewed.
        self.to_out = nn.Sequential(
            nn.Linear(n_head * self.d_v, dim_field, bias=False), nn.LayerNorm(dim_field), nn.Dropout(dropout)
        )

        self.track_pattern = track_pattern
        self.gumbel_temp = gumbel_temp

    def forward(self, cond_emb, y_mask=None):
        bs, len_q, len_k, len_v = cond_emb.size(0), self.n_q_field, cond_emb.size(1), cond_emb.size(1)
        # len_q == len_k when no external columns; len_q < len_k when external columns are appended
        assert len_q <= len_k
        q = self.feature_net_q.reshape(len_q, self.n_head, self.d_k)
        k = self.w_k(cond_emb).reshape(bs, len_k, self.n_head, self.d_k)
        v = self.w_v(cond_emb).reshape(bs, len_v, self.n_head, self.d_v)
        # q: (1, n_head, len_q, d_k)  — no batch dim; broadcast over samples
        q = q.unsqueeze(0).transpose(1, 2)
        # k, v: (bs, n_head, len_k, d_k/d_v)
        k, v = k.transpose(1, 2), v.transpose(1, 2)

        # Diagonal mask applied once to selection_logits so gate/L1 naturally exclude self-connections.
        diag_mask = torch.eye(self.n_q_field, self.n_k_field, dtype=torch.bool, device=cond_emb.device)
        sel_logits_masked = self.selection_logits.masked_fill(diag_mask, float('-inf'))
        # --- TEST ONLY: restrict query row 14 to attend only to key cols {0, 12, 15} ---
        # Forced -inf elsewhere (gate->0, blocked); large positive on the three (gate->1, log_prior->0).
        # test_row = torch.full((self.n_k_field,), float('-inf'), device=cond_emb.device)
        # # test_row[[4, 8, 9, 10, 11,]] = 30.0
        # test_row[[4, 8, 9]] = 30.0
        # sel_logits_masked = sel_logits_masked.clone()
        # sel_logits_masked[14] = test_row
        # --- end TEST ONLY ---
        # Gumbel-sigmoid log-prior: add Gumbel(0,1) noise during training; clean sigmoid at eval.
        # Hard threshold at 0.5 — connections below it are fully blocked (log_prior → -inf).
        if self.training:
            u = torch.rand_like(sel_logits_masked).clamp(1e-8, 1 - 1e-8)
            logistic_noise = u.log() - (1 - u).log()  # G1 - G2 where G1, G2 ~ Gumbel(0,1)
            gumbel_sig = torch.sigmoid((sel_logits_masked + logistic_noise) / self.gumbel_temp)
        else:
            gumbel_sig = torch.sigmoid(sel_logits_masked / self.gumbel_temp)
        hard_gate = torch.where(gumbel_sig < 0.5, torch.zeros_like(gumbel_sig), gumbel_sig)
        log_prior = torch.log(hard_gate)  # 0 entries become -inf, blocking those connections

        # Local logits: raw QK similarity with diagonal and y_mask applied.
        # y_mask is conceptually local (data-dependent), so it belongs here before the structural prior.
        # Q: (1, n_head, len_q, d_k) * K^T: (bs, n_head, d_k, len_k) → (bs, n_head, len_q, len_k)
        local_logits = torch.matmul(q / self.scale, k.transpose(2, 3))
        local_logits = local_logits.masked_fill(diag_mask, float('-inf'))
        if y_mask is not None:
            # y_mask: (bs, len_k) → (bs, 1, 1, len_k) to broadcast over heads and query positions
            local_logits = local_logits.masked_fill(~y_mask.unsqueeze(1).unsqueeze(2), float('-inf'))

        # Final attention: add log_prior bias (broadcast over batch and head dims), then softmax.
        # (bs, n_head, len_q, len_k) + (1, 1, n_q_field, n_k_field)
        final_logits = local_logits + log_prior.unsqueeze(0).unsqueeze(0)
        # Detect all-inf rows before softmax: passing them through would produce NaN in both the
        # forward output and the backward gradients, corrupting model parameters.
        # Zero those rows in final_logits so softmax is well-defined, then zero the resulting
        # (spurious uniform) attention rows so these query positions contribute nothing to the output.
        all_inf_rows = (final_logits == float('-inf')).all(dim=-1, keepdim=True)
        final_logits = torch.where(all_inf_rows, torch.zeros_like(final_logits), final_logits)
        final_attn = F.softmax(final_logits, dim=-1)
        final_attn = torch.where(all_inf_rows, torch.zeros_like(final_attn), final_attn)

        # weighted sum of values: (bs, n_head, len_q, len_k) * (bs, n_head, len_k, d_v)
        #                       → (bs, n_head, len_q, d_v)
        out = torch.matmul(final_attn, v)
        # (bs, n_head, len_q, d_v) → (bs, len_q, n_head * d_v)
        out = out.transpose(1, 2).reshape(bs, len_q, -1)
        out = self.to_out(out)

        # Gate: sigmoid of masked logits → diagonal is 0, not counted in L1.
        self.gate = torch.sigmoid(sel_logits_masked)
        self.gate_logits_masked = sel_logits_masked

        if self.track_pattern and not self.training:
            self.last_local_logits = local_logits.detach().cpu()
            self.last_final_attn = final_attn.detach().cpu()

        return out


class FnBlockInput(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        is_res=False,
        dropout_rate=0.0,
    ):
        super().__init__()
        self.is_res = is_res

        self.norm = nn.LayerNorm(input_dim)
        self.linear = nn.Linear(input_dim, output_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        h = self.norm(x)
        h = self.linear(h)
        h = self.act(h)
        h = self.dropout(h)
        return h + x if self.is_res else h


class EmbeddingNet(nn.Module):
    def __init__(self, num_cols_index, cat_cols_index, cols_nunique_ls, emb_size, dropout_p):
        super().__init__()
        self.num_cols_index = num_cols_index
        self.cat_cols_index = cat_cols_index
        self.dropout_p = dropout_p
        self.cols_nunique_ls = cols_nunique_ls
        self.emb_size = emb_size

        self.num_embeddings = nn.ParameterList(
            [nn.Parameter(torch.randn(1, self.emb_size)) for _ in self.num_cols_index]
        )

        self.cat_embeddings = nn.ModuleList(
            [
                nn.Embedding(
                    num_embeddings=self.cols_nunique_ls[idx],
                    embedding_dim=self.emb_size,
                )
                for idx in self.cat_cols_index
            ]
        )

        self.dropout = nn.Dropout(p=dropout_p)
        self.emb_norm_layer = nn.LayerNorm(self.emb_size)

    def forward(self, y):
        batch_size = y.shape[0]
        num_features = y.shape[1]

        all_embeddings = [None] * num_features

        for i, col_idx in enumerate(self.num_cols_index):
            num_values = y[:, col_idx].view(batch_size, 1)
            embedding = self.num_embeddings[i]
            all_embeddings[col_idx] = num_values * embedding

        for i, col_idx in enumerate(self.cat_cols_index):
            cat_values = y[:, col_idx].long()
            all_embeddings[col_idx] = self.cat_embeddings[i](cat_values)

        y_embedded = torch.stack(all_embeddings, dim=1)
        y_embedded = self.emb_norm_layer(y_embedded)
        y_embedded = self.dropout(y_embedded)
        return y_embedded


class SharedFnBlockInputTAdaptN(nn.Module):
    """
    Shared version of FnBlockInputTAdaptN.
    Operates on (batch, n_fields, d_model) tensors.
    In the original, cond_emb only appears at the initial concat; inside blocks only c = t_emd.
    So field_emb does NOT appear here — c = t_emd.unsqueeze(1) broadcasts over n_fields.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        cond_mode,
        cond_dim,
        is_res=True,
        dropout_rate=0.0,
    ):
        assert cond_mode in ['input_t_adapn', 'input_t_adapn_gate']
        super().__init__()
        self.cond_mode = cond_mode
        self.is_res = is_res

        self.norm = nn.LayerNorm(input_dim)
        self.linear = nn.Linear(input_dim, output_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        self.use_gate = self.cond_mode == 'input_t_adapn_gate'
        n_chunks = 3 if self.use_gate else 2
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, n_chunks * output_dim),
        )

    def forward(self, x, t_emd):
        # x:     (batch, n_fields, d_model)
        # t_emd: (batch, d_model)
        h = self.norm(x)

        c = t_emd.unsqueeze(1)  # (batch, 1, d_model) — broadcasts over n_fields
        chunks = torch.chunk(self.cond_proj(c), 3 if self.use_gate else 2, dim=-1)
        h = h * (chunks[0] + 1) + chunks[1]

        h = self.linear(h)
        h = self.act(h)
        h = self.dropout(h)

        if self.use_gate:
            h = h * chunks[2]

        return h + x if self.is_res else h


class SharedFnBlockInputTAdaptNT(nn.Module):
    """
    Time-variant of SharedFnBlockInputTAdaptN (field_emb_with_time=True).
    field_emb is injected here alongside t_emd: c = t_emd + field_emb.
    Used inside SharedFeatureNetInputTAdaptNT blocks.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        cond_mode,
        cond_dim,
        is_res=True,
        dropout_rate=0.0,
    ):
        assert cond_mode in ['input_t_adapn', 'input_t_adapn_gate']
        super().__init__()
        self.cond_mode = cond_mode
        self.is_res = is_res

        self.norm = nn.LayerNorm(input_dim)
        self.linear = nn.Linear(input_dim, output_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        self.use_gate = self.cond_mode == 'input_t_adapn_gate'
        n_chunks = 3 if self.use_gate else 2
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, n_chunks * output_dim),
        )

    def forward(self, x, t_emd, field_emb):
        # x:        (batch, n_fields, d_model)
        # t_emd:    (batch, d_model)
        # field_emb:(n_fields, d_model)
        h = self.norm(x)

        c = t_emd.unsqueeze(1) + field_emb.unsqueeze(0)  # (batch, n_fields, d_model)
        chunks = torch.chunk(self.cond_proj(c), 3 if self.use_gate else 2, dim=-1)
        h = h * (chunks[0] + 1) + chunks[1]

        h = self.linear(h)
        h = self.act(h)
        h = self.dropout(h)

        if self.use_gate:
            h = h * chunks[2]

        return h + x if self.is_res else h


class SharedFnBlockAdaptN(nn.Module):
    """
    Shared version of FnBlockAdaptN.
    Operates on (batch, n_fields, d_model) tensors.
    Conditioning: c = t_emd + cond_emb + field_emb, used for adaptive norm (and optional gate).
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        cond_mode,
        cond_dim,
        is_res=True,
        dropout_rate=0.0,
    ):
        assert cond_mode in ['adapn', 'adapn_gate']
        super().__init__()
        self.cond_mode = cond_mode
        self.is_res = is_res

        self.norm = nn.LayerNorm(input_dim)
        self.linear = nn.Linear(input_dim, output_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

        self.use_gate = self.cond_mode == 'adapn_gate'
        n_chunks = 3 if self.use_gate else 2
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, n_chunks * output_dim),
        )

    def forward(self, x, t_emd, cond_emb, field_emb):
        # x:        (batch, n_fields, d_model)
        # t_emd:    (batch, d_model)
        # cond_emb: (batch, n_fields, d_model)
        # field_emb:(n_fields, d_model)
        h = self.norm(x)

        c = t_emd.unsqueeze(1) + cond_emb + field_emb.unsqueeze(0)  # (batch, n_fields, d_model)
        chunks = torch.chunk(self.cond_proj(c), 3 if self.use_gate else 2, dim=-1)
        h = h * (chunks[0] + 1) + chunks[1]

        h = self.linear(h)
        h = self.act(h)
        h = self.dropout(h)

        if self.use_gate:
            h = h * chunks[2]

        return h + x if self.is_res else h


class SharedFeatureNetInput(nn.Module):
    """
    Shared feature network for cond_mode='input'.
    All fields are processed by a single shared network.
    Field identity is provided via field_emb, concatenated at the input alongside
    proj_x, t_emd, and cond_emb (same injection style as the original per-field net).
    """

    def __init__(
        self,
        dim_data_ls,
        d_model,
        f_net_num_layers,
        is_res=True,
        dropout_rate=0.0,
    ):
        super().__init__()
        self.dim_data_ls = dim_data_ls

        self.input_projs = nn.ModuleList([nn.Linear(dim, d_model) for dim in dim_data_ls])
        # [proj_x, t_emd, cond_emb, field_emb] → 4 * d_model
        self.concat_proj = nn.Linear(4 * d_model, d_model)
        hidden_dim_ls = [d_model] * (f_net_num_layers + 1)
        self.ff_net = nn.ModuleList(
            [
                FnBlockInput(
                    input_dim=hidden_dim_ls[i],
                    output_dim=hidden_dim_ls[i + 1],
                    is_res=is_res,
                    dropout_rate=dropout_rate,
                )
                for i in range(len(hidden_dim_ls) - 1)
            ]
        )
        self.output_projs = nn.ModuleList([nn.Linear(d_model, dim) for dim in dim_data_ls])

    def forward(self, x_splits, t_emd, cond_emb, field_emb):
        # x_splits:  list of n_fields tensors, each (batch, dim_i)
        # t_emd:     (batch, d_model)
        # cond_emb:  (batch, n_fields, d_model)
        # field_emb: (n_fields, d_model)

        proj_xs = [proj(x) for proj, x in zip(self.input_projs, x_splits)]
        proj_x = torch.stack(proj_xs, dim=1)  # (batch, n_fields, d_model)

        batch, n_fields, _ = proj_x.shape
        t_expanded = t_emd.unsqueeze(1).expand(batch, n_fields, -1)  # (batch, n_fields, d_model)
        fe_expanded = field_emb.unsqueeze(0).expand(batch, -1, -1)  # (batch, n_fields, d_model)
        h = torch.cat([proj_x, t_expanded, cond_emb, fe_expanded], dim=-1)  # (batch, n_fields, 4*d_model)
        h = self.concat_proj(h)  # (batch, n_fields, d_model)

        for layer in self.ff_net:
            h = layer(h)  # FnBlockInput: LayerNorm+Linear on last dim, works for 3D tensors

        return [self.output_projs[i](h[:, i, :]) for i in range(n_fields)]


class SharedFeatureNetInputTAdaptN(nn.Module):
    """
    Shared feature network for cond_mode='input_t_adapn' or 'input_t_adapn_gate'.
    cond_emb is concatenated at the input (with proj_x and field_emb).
    Inside each block, conditioning is t_emd only (no cond_emb or field_emb per-layer),
    mirroring the original where only t_emd is used inside FnBlockInputTAdaptN.
    """

    def __init__(
        self,
        dim_data_ls,
        d_model,
        f_net_num_layers,
        cond_mode,
        is_res=True,
        dropout_rate=0.0,
    ):
        super().__init__()
        self.dim_data_ls = dim_data_ls

        self.input_projs = nn.ModuleList([nn.Linear(dim, d_model) for dim in dim_data_ls])
        # [proj_x, cond_emb, field_emb] → 3 * d_model
        self.concat_proj = nn.Linear(3 * d_model, d_model)
        hidden_dim_ls = [d_model] * (f_net_num_layers + 1)
        self.ff_net = nn.ModuleList(
            [
                SharedFnBlockInputTAdaptN(
                    input_dim=hidden_dim_ls[i],
                    output_dim=hidden_dim_ls[i + 1],
                    cond_mode=cond_mode,
                    cond_dim=d_model,
                    is_res=is_res,
                    dropout_rate=dropout_rate,
                )
                for i in range(len(hidden_dim_ls) - 1)
            ]
        )
        self.output_projs = nn.ModuleList([nn.Linear(d_model, dim) for dim in dim_data_ls])

    def forward(self, x_splits, t_emd, cond_emb, field_emb):
        # x_splits:  list of n_fields tensors, each (batch, dim_i)
        # t_emd:     (batch, d_model)
        # cond_emb:  (batch, n_fields, d_model)  — first attn output only
        # field_emb: (n_fields, d_model)

        proj_xs = [proj(x) for proj, x in zip(self.input_projs, x_splits)]
        proj_x = torch.stack(proj_xs, dim=1)  # (batch, n_fields, d_model)

        batch, n_fields, _ = proj_x.shape
        fe_expanded = field_emb.unsqueeze(0).expand(batch, -1, -1)  # (batch, n_fields, d_model)
        h = torch.cat([proj_x, cond_emb, fe_expanded], dim=-1)  # (batch, n_fields, 3*d_model)
        h = self.concat_proj(h)  # (batch, n_fields, d_model)

        for layer in self.ff_net:
            h = layer(h, t_emd=t_emd)

        return [self.output_projs[i](h[:, i, :]) for i in range(n_fields)]


class SharedFeatureNetInputTAdaptNT(nn.Module):
    """
    Time-variant of SharedFeatureNetInputTAdaptN (field_emb_with_time=True).
    cond_emb is concatenated at the input (no field_emb here — 2*d_model concat).
    Inside each block, conditioning is t_emd + field_emb.
    """

    def __init__(
        self,
        dim_data_ls,
        d_model,
        f_net_num_layers,
        cond_mode,
        is_res=True,
        dropout_rate=0.0,
    ):
        super().__init__()
        self.dim_data_ls = dim_data_ls

        self.input_projs = nn.ModuleList([nn.Linear(dim, d_model) for dim in dim_data_ls])
        # [proj_x, cond_emb] → 2 * d_model  (no field_emb at input)
        self.concat_proj = nn.Linear(2 * d_model, d_model)
        hidden_dim_ls = [d_model] * (f_net_num_layers + 1)
        self.ff_net = nn.ModuleList(
            [
                SharedFnBlockInputTAdaptNT(
                    input_dim=hidden_dim_ls[i],
                    output_dim=hidden_dim_ls[i + 1],
                    cond_mode=cond_mode,
                    cond_dim=d_model,
                    is_res=is_res,
                    dropout_rate=dropout_rate,
                )
                for i in range(len(hidden_dim_ls) - 1)
            ]
        )
        self.output_projs = nn.ModuleList([nn.Linear(d_model, dim) for dim in dim_data_ls])

    def forward(self, x_splits, t_emd, cond_emb, field_emb):
        # x_splits:  list of n_fields tensors, each (batch, dim_i)
        # t_emd:     (batch, d_model)
        # cond_emb:  (batch, n_fields, d_model)  — first attn output only
        # field_emb: (n_fields, d_model)

        proj_xs = [proj(x) for proj, x in zip(self.input_projs, x_splits)]
        proj_x = torch.stack(proj_xs, dim=1)  # (batch, n_fields, d_model)

        h = torch.cat([proj_x, cond_emb], dim=-1)  # (batch, n_fields, 2*d_model)
        h = self.concat_proj(h)  # (batch, n_fields, d_model)

        n_fields = proj_x.shape[1]
        for layer in self.ff_net:
            h = layer(h, t_emd=t_emd, field_emb=field_emb)

        return [self.output_projs[i](h[:, i, :]) for i in range(n_fields)]


class SharedFeatureNetAdaptN(nn.Module):
    """
    Shared feature network for cond_mode='adapn' or 'adapn_gate'.
    Field identity is injected via field_emb inside each shared block's adaptive norm:
    c = t_emd + cond_emb + field_emb.
    """

    def __init__(
        self,
        dim_data_ls,
        d_model,
        f_net_num_layers,
        cond_mode,
        is_res=True,
        dropout_rate=0.0,
    ):
        super().__init__()
        self.dim_data_ls = dim_data_ls

        self.input_projs = nn.ModuleList([nn.Linear(dim, d_model) for dim in dim_data_ls])
        hidden_dim_ls = [d_model] * (f_net_num_layers + 1)
        self.ff_net = nn.ModuleList(
            [
                SharedFnBlockAdaptN(
                    input_dim=hidden_dim_ls[i],
                    output_dim=hidden_dim_ls[i + 1],
                    cond_mode=cond_mode,
                    cond_dim=d_model,
                    is_res=is_res,
                    dropout_rate=dropout_rate,
                )
                for i in range(len(hidden_dim_ls) - 1)
            ]
        )
        self.output_projs = nn.ModuleList([nn.Linear(d_model, dim) for dim in dim_data_ls])

    def forward(self, x_splits, t_emd, layer_cond_embs, field_emb):
        # x_splits:       list of n_fields tensors, each (batch, dim_i)
        # t_emd:          (batch, d_model)
        # layer_cond_embs:list of f_net_num_layers elements, each (batch, n_fields, d_model) or None
        # field_emb:      (n_fields, d_model)

        proj_xs = [proj(x) for proj, x in zip(self.input_projs, x_splits)]
        h = torch.stack(proj_xs, dim=1)  # (batch, n_fields, d_model)

        for layer_idx, layer in enumerate(self.ff_net):
            ce = layer_cond_embs[layer_idx]
            if ce is None:
                ce = layer_cond_embs[0]
            h = layer(h, t_emd=t_emd, cond_emb=ce, field_emb=field_emb)

        n_fields = h.shape[1]
        return [self.output_projs[i](h[:, i, :]) for i in range(n_fields)]


class SharedStarDiffusionNet(nn.Module):
    """
    Drop-in replacement for StarDiffusionNet where all fields share a single feature network.
    Per-field identity is provided via a learnable field_emb parameter, injected in the same
    manner as conditional embeddings for each cond_mode.

    Return signature is identical to StarDiffusionNet: (final_output, feature_dim_ls).
    """

    def __init__(
        self,
        cols_nunique_ls,
        dim_data_ls,
        cat_cols_index,
        num_cols_index,
        ext_cols_index,
        d_model,
        n_head,
        f_net_num_layers,
        cond_mode,
        is_res,
        dropout_p=0.0,
        init_weights='default',
        track_pattern=False,
        n_attn_layers=1,
        field_emb_with_time=False,
        gumbel_temp=1.0,
    ):
        assert cond_mode in ['input', 'input_t_adapn', 'input_t_adapn_gate', 'adapn', 'adapn_gate']
        super().__init__()

        self.cols_nunique_ls = cols_nunique_ls
        self.dim_data_ls = dim_data_ls
        self.cat_cols_index = cat_cols_index
        self.num_cols_index = num_cols_index
        self.ext_cols_index = ext_cols_index
        self.dropout_p = dropout_p
        self.f_net_num_layers = f_net_num_layers
        self.is_res = is_res
        self.track_pattern = track_pattern
        self.n_attn_layers = n_attn_layers
        self.d_model = d_model
        self.n_head = n_head
        self.cond_mode = cond_mode
        self.field_emb_with_time = field_emb_with_time
        self.gumbel_temp = gumbel_temp

        assert self.n_attn_layers == 1 or self.n_attn_layers == self.f_net_num_layers

        n_fields = len(dim_data_ls)
        self.n_fields = n_fields

        # Learnable field identity embedding — one embedding per field
        self.field_emb = nn.Parameter(torch.randn(n_fields, d_model))

        self.cond_embedding_net = EmbeddingNet(
            num_cols_index=self.num_cols_index,
            cat_cols_index=self.cat_cols_index,
            cols_nunique_ls=self.cols_nunique_ls,
            emb_size=self.d_model,
            dropout_p=self.dropout_p,
        )

        self.attn_blocks = nn.ModuleList(
            [
                AttentionBlock(
                    n_q_field=n_fields,
                    n_k_field=len(self.cat_cols_index) + len(self.num_cols_index),
                    n_head=self.n_head,
                    dim_field=self.d_model,
                    dropout=dropout_p,
                    track_pattern=self.track_pattern,
                    gumbel_temp=self.gumbel_temp,
                )
                for _ in range(self.n_attn_layers)
            ]
        )

        if cond_mode == 'input':
            self.shared_net = SharedFeatureNetInput(
                dim_data_ls=dim_data_ls,
                d_model=d_model,
                f_net_num_layers=f_net_num_layers,
                is_res=is_res,
                dropout_rate=dropout_p,
            )
        elif cond_mode in ('input_t_adapn', 'input_t_adapn_gate'):
            feat_net_cls = SharedFeatureNetInputTAdaptNT if field_emb_with_time else SharedFeatureNetInputTAdaptN
            self.shared_net = feat_net_cls(
                dim_data_ls=dim_data_ls,
                d_model=d_model,
                f_net_num_layers=f_net_num_layers,
                cond_mode=cond_mode,
                is_res=is_res,
                dropout_rate=dropout_p,
            )
        elif cond_mode in ('adapn', 'adapn_gate'):
            self.shared_net = SharedFeatureNetAdaptN(
                dim_data_ls=dim_data_ls,
                d_model=d_model,
                f_net_num_layers=f_net_num_layers,
                cond_mode=cond_mode,
                is_res=is_res,
                dropout_rate=dropout_p,
            )

        self.time_emb_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        if init_weights == 'default':
            self.initialize_weights()

    def forward(self, x, time_step, y, y_mask=None):
        # Step 1: condition embeddings
        y_embedded = self.cond_embedding_net(y)  # (batch, n_k_fields, d_model)

        # Step 2: attention — output is (batch, n_fields, d_model) for each attn layer
        cond_embs = []
        for attn_block in self.attn_blocks:
            cond_emb = attn_block(y_embedded, y_mask)  # (batch, n_fields, d_model)
            cond_embs.append(cond_emb)

        # Step 3: build per-layer cond_emb list for adapn modes
        # (None entries fall back to cond_embs[0] inside SharedFeatureNetAdaptN)
        layer_cond_embs = [None] * self.f_net_num_layers
        for i in range(self.n_attn_layers):
            layer_cond_embs[i] = cond_embs[i]

        # Step 4: time embedding
        time_emb = self.time_emb_proj(self.timestep_embedding(time_step, self.d_model))
        # (batch, d_model)

        # Step 5: split x per field
        x_splits = list(torch.split(x, self.dim_data_ls, dim=1))

        # Step 6: run shared net
        if self.cond_mode == 'input' or self.cond_mode in ('input_t_adapn', 'input_t_adapn_gate'):
            outputs = self.shared_net(x_splits, time_emb, cond_embs[0], self.field_emb)
        elif self.cond_mode in ('adapn', 'adapn_gate'):
            outputs = self.shared_net(x_splits, time_emb, layer_cond_embs, self.field_emb)

        # Step 7: concatenate and return — identical signature to StarDiffusionNet
        final_output = torch.cat(outputs, dim=1)
        feature_dim_ls = [out.shape[-1] for out in outputs]
        return final_output, feature_dim_ls

    def initialize_weights(self):
        def _xavier_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        def _kaiming_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        def _normal_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        # the baisc init method
        self.apply(_normal_init)
        # (nearly) zero init scale/shift in adaptive norm or / gate
        for block in self.shared_net.ff_net:
            if hasattr(block, 'cond_proj'):
                linear = block.cond_proj[1]
                nn.init.uniform_(linear.weight, -1e-4, 1e-4)
                # nn.init.zeros_(linear.weight)
                nn.init.zeros_(linear.bias)

        # init cond embedding layers
        # for p in self.cond_embedding_net.num_embeddings:
        #     nn.init.normal_(p, std=0.01)
        # for emb in self.cond_embedding_net.cat_embeddings:
        #     nn.init.normal_(emb.weight, std=0.01)

        # some test of other component
        # nn.init.normal_(self.field_emb, std=0.02)
        # self.time_emb_proj.apply(_kaiming_init)
        # for attn_block in self.attn_blocks:
        #     attn_block.apply(_xavier_init)

    def timestep_embedding(self, timesteps, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
            device=timesteps.device
        )
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding
