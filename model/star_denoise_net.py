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

        self.n_q_field = n_q_field
        self.n_k_field = n_k_field
        self.n_head = n_head
        assert dim_field % n_head == 0
        self.d_k = dim_field // n_head
        self.d_v = self.d_k

        self.scale = self.d_k**0.5

        self.feature_net_q = nn.Parameter(torch.randn(self.n_q_field, self.n_head * self.d_k))
        self.w_k = nn.Linear(dim_field, self.n_head * self.d_k, bias=False)
        self.w_v = nn.Linear(dim_field, self.n_head * self.d_k, bias=False)

        # Shared-across-heads log-prior parameter.
        # sigmoid(0) = 0.5 → all positions half-on initially; L1 penalty drives sparsity.
        self.selection_logits = nn.Parameter(torch.zeros(self.n_q_field, self.n_k_field))

        # when the conditional embeddings are build with this component,
        # since there are values being ignored when they are nan,
        # use a normlayer to control the scale
        self.to_out = nn.Sequential(
            nn.Linear(n_head * self.d_v, dim_field, bias=False), nn.LayerNorm(dim_field), nn.Dropout(dropout)
        )

        self.track_pattern = track_pattern
        self.gumbel_temp = gumbel_temp

    def forward(self, cond_emb, y_mask=None):
        bs, len_q, len_k, len_v = cond_emb.size(0), self.n_q_field, cond_emb.size(1), cond_emb.size(1)
        # = when the data is not extended with external data; < when extended cols are present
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
        self.gate_logits_masked = self.gate

        if self.track_pattern and not self.training:
            local_attn = F.softmax(local_logits, dim=-1)
            # Same NaN-row replacement as final_attn; see explanation above.
            nan_rows = torch.isnan(local_attn).all(dim=-1)
            local_attn = torch.where(nan_rows.unsqueeze(-1), torch.zeros_like(local_attn), local_attn)
            self.last_local_attn = local_attn.detach().cpu()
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
        h = x
        h = self.norm(h)
        h = self.linear(h)
        h = self.act(h)
        h = self.dropout(h)
        return h + x if self.is_res else h


class FnBlockInputTAdaptN(nn.Module):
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
        h = x
        h = self.norm(h)

        chunks = torch.chunk(self.cond_proj(t_emd), 3 if self.use_gate else 2, dim=1)
        h = h * (chunks[0] + 1) + chunks[1]

        h = self.linear(h)
        h = self.act(h)
        h = self.dropout(h)

        if self.use_gate:
            h = h * chunks[2]

        return h + x if self.is_res else h


class FnBlockAdaptN(nn.Module):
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

    def forward(self, x, t_emd, cond_emb):
        h = x
        h = self.norm(h)

        chunks = torch.chunk(self.cond_proj(t_emd + cond_emb), 3 if self.use_gate else 2, dim=1)
        h = h * (chunks[0] + 1) + chunks[1]

        h = self.linear(h)
        h = self.act(h)
        h = self.dropout(h)

        if self.use_gate:
            h = h * chunks[2]

        return h + x if self.is_res else h


class FeatureNetInput(nn.Module):
    def __init__(
        self,
        data_dim,
        d_model,
        f_net_num_layers,
        is_res=True,
        dropout_rate=0.0,
    ):
        super().__init__()

        # project to the global dimension
        self.proj = nn.Linear(data_dim, d_model)
        # Additional projection for concatenated features (proj_x + t_emd + cond_emb)
        self.concat_proj = nn.Linear(d_model + d_model + d_model, d_model)
        # self.proj=nn.Sequential(
        #     nn.Linear(data_dim, d_model),
        #     nn.LayerNorm(d_model)
        # )

        # e.g., 3 layer need 4 specified dim, including the first input one
        # maintain the same hidden dimension size so that there could be residual design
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
        # final layer to project back to the data dimension
        self.final_proj = nn.Linear(hidden_dim_ls[-1], data_dim)

    def forward(self, x, t_emd, cond_emb):
        # data space to embedding space
        proj_x = self.proj(x)

        # Due to the design in the upstream code, `cond_emb` might be a list.
        # In this case, only the first attention mechanism is needed,
        # and other elements are essentially `None`.
        cond_emb_to_use = cond_emb[0] if isinstance(cond_emb, list) else cond_emb

        # addition-based approach:
        # h = h + t_emd + (cond_emb[0] if isinstance(cond_emb, list) else cond_emb)

        # concatenate projected x with embeddings
        h = torch.cat([proj_x, t_emd, cond_emb_to_use], dim=-1)
        h = self.concat_proj(h)

        for layer in self.ff_net:
            h = layer(h)
        h = self.final_proj(h)
        return h


class FeatureNetInputTAdaptN(nn.Module):
    def __init__(
        self,
        data_dim,
        d_model,
        f_net_num_layers,
        cond_mode,
        is_res=True,
        dropout_rate=0.0,
    ):
        super().__init__()

        self.cond_mode = cond_mode

        # project to the global dimension
        self.proj = nn.Linear(data_dim, d_model)
        # Additional projection for concatenated features (proj_x + cond_emb)
        self.concat_proj = nn.Linear(d_model + d_model, d_model)
        # self.proj=nn.Sequential(
        #     nn.Linear(data_dim, d_model),
        #     nn.LayerNorm(d_model)
        # )

        # e.g., 3 layer need 4 specified dim, including the first input one
        # maintain the same hidden dimension size so that there could be residual design
        hidden_dim_ls = [d_model] * (f_net_num_layers + 1)
        self.ff_net = nn.ModuleList(
            [
                FnBlockInputTAdaptN(
                    hidden_dim_ls[i],
                    hidden_dim_ls[i + 1],
                    cond_mode=cond_mode,
                    cond_dim=d_model,
                    is_res=is_res,
                    dropout_rate=dropout_rate,
                )
                for i in range(len(hidden_dim_ls) - 1)
            ]
        )
        # final layer to project back to the data dimension
        self.final_proj = nn.Linear(hidden_dim_ls[-1], data_dim)

    def forward(self, x, t_emb, cond_emb):
        #  data space to embedding space
        proj_x = self.proj(x)

        # addition-based approach:
        # h += (cond_emb[0] if isinstance(cond_emb, list) else cond_emb)

        # concatenate projected x with embeddings
        cond_emb_to_use = cond_emb[0] if isinstance(cond_emb, list) else cond_emb
        h = torch.cat([proj_x, cond_emb_to_use], dim=-1)
        h = self.concat_proj(h)

        for layer in self.ff_net:
            h = layer(h, t_emd=t_emb)
        h = self.final_proj(h)
        return h


class FeatureNetAdaptN(nn.Module):
    def __init__(
        self,
        data_dim,
        d_model,
        f_net_num_layers,
        cond_mode,
        is_res=True,
        dropout_rate=0.0,
    ):
        super().__init__()

        self.cond_mode = cond_mode

        # project to the global dimension
        self.proj = nn.Linear(data_dim, d_model)
        # self.proj=nn.Sequential(
        #     nn.Linear(data_dim, d_model),
        #     nn.LayerNorm(d_model)
        # )

        # e.g., 3 layer need 4 specified dim, including the first input one
        # maintain the same hidden dimension size so that there could be residual design
        hidden_dim_ls = [d_model] * (f_net_num_layers + 1)
        self.ff_net = nn.ModuleList(
            [
                FnBlockAdaptN(
                    hidden_dim_ls[i],
                    hidden_dim_ls[i + 1],
                    cond_mode=cond_mode,
                    cond_dim=d_model,
                    is_res=is_res,
                    dropout_rate=dropout_rate,
                )
                for i in range(len(hidden_dim_ls) - 1)
            ]
        )
        # final layer to project back to the data dimension
        self.final_proj = nn.Linear(hidden_dim_ls[-1], data_dim)

    def forward(self, x, t_emd, cond_emb):
        h = self.proj(x)
        # send both the time and condition embedding,
        for layer, ce in zip(self.ff_net, cond_emb):
            # if the multiple layer attention mechanism is not used,
            # there will be only one attention layer that generate only
            # one attention value,and all other elements in the attention
            # value list is None. We use the first and the only attention
            # value in all the layers.
            if ce is None:
                ce = cond_emb[0]
            h = layer(h, t_emd=t_emd, cond_emb=ce)
        h = self.final_proj(h)
        return h


class EmbeddingNet(nn.Module):
    def __init__(self, num_cols_index, cat_cols_index, cols_nunique_ls, emb_size, dropout_p):
        super().__init__()
        self.num_cols_index = num_cols_index
        self.cat_cols_index = cat_cols_index
        self.dropout_p = dropout_p
        self.cols_nunique_ls = cols_nunique_ls
        self.emb_size = emb_size

        # Create embeddings for numerical columns
        self.num_embeddings = nn.ParameterList(
            [nn.Parameter(torch.randn(1, self.emb_size)) for _ in self.num_cols_index]
        )

        # Create embeddings for categorical columns
        self.cat_embeddings = nn.ModuleList(
            [
                nn.Embedding(
                    num_embeddings=self.cols_nunique_ls[idx],
                    embedding_dim=self.emb_size,
                )
                for idx in self.cat_cols_index
            ]
        )

        # for embeddings
        self.dropout = nn.Dropout(p=dropout_p)
        self.emb_norm_layer = nn.LayerNorm(self.emb_size)

    def forward(self, y):
        # conditions part
        ####################################################
        batch_size = y.shape[0]
        num_features = y.shape[1]

        all_embeddings = [None] * num_features

        # Process numerical columns
        for i, col_idx in enumerate(self.num_cols_index):
            num_values = y[:, col_idx]
            num_values = num_values.view(batch_size, 1)

            embedding = self.num_embeddings[i]
            embedded = num_values * embedding

            all_embeddings[col_idx] = embedded

        # Process categorical columns
        for i, col_idx in enumerate(self.cat_cols_index):
            cat_values = y[:, col_idx].long()
            embedded = self.cat_embeddings[i](cat_values)

            all_embeddings[col_idx] = embedded

        # Stack all embeddings while maintaining the original order
        y_embedded = torch.stack(all_embeddings, dim=1)
        # Apply dropout and layer normalization
        y_embedded = self.emb_norm_layer(y_embedded)
        y_embedded = self.dropout(y_embedded)
        return y_embedded


class StarDiffusionNet(nn.Module):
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
        gumbel_temp=1.0,
    ):
        assert cond_mode in [
            'input',
            'input_t_adapn',
            'input_t_adapn_gate',
            'adapn',
            'adapn_gate',
        ]
        super().__init__()
        # a list storing the number of categories for each categorical column
        self.cols_nunique_ls = cols_nunique_ls
        # number of categories or 1 for numerical
        self.dim_data_ls = dim_data_ls
        self.cat_cols_index = cat_cols_index
        self.num_cols_index = num_cols_index
        self.ext_cols_index = ext_cols_index
        self.dropout_p = dropout_p
        self.f_net_num_layers = f_net_num_layers
        self.is_res = is_res
        self.track_pattern = track_pattern
        self.n_attn_layers = n_attn_layers
        self.gumbel_temp = gumbel_temp

        assert self.n_attn_layers == 1 or self.n_attn_layers == self.f_net_num_layers

        # the main dimension (used in embedding, attention)
        self.d_model = d_model
        # number of the heads in attention
        self.n_head = n_head
        self.cond_mode = cond_mode

        self.cond_embedding_net = EmbeddingNet(
            num_cols_index=self.num_cols_index,
            cat_cols_index=self.cat_cols_index,
            cols_nunique_ls=self.cols_nunique_ls,
            emb_size=self.d_model,
            dropout_p=self.dropout_p,
        )

        # feature net wise attention
        self.attn_blocks = nn.ModuleList(
            [
                AttentionBlock(
                    len(self.dim_data_ls),
                    len(self.cat_cols_index) + len(self.num_cols_index),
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
            self.feature_wise_nets = nn.ModuleList(
                [
                    FeatureNetInput(
                        data_dim=dim,
                        d_model=self.d_model,
                        f_net_num_layers=self.f_net_num_layers,
                        is_res=self.is_res,
                        dropout_rate=self.dropout_p,
                    )
                    for dim in dim_data_ls
                ]
            )
        elif cond_mode == 'adapn' or cond_mode == 'adapn_gate':
            self.feature_wise_nets = nn.ModuleList(
                [
                    FeatureNetAdaptN(
                        data_dim=dim,
                        d_model=self.d_model,
                        f_net_num_layers=self.f_net_num_layers,
                        cond_mode=self.cond_mode,
                        is_res=self.is_res,
                        dropout_rate=self.dropout_p,
                    )
                    for dim in dim_data_ls
                ]
            )
        elif cond_mode == 'input_t_adapn' or cond_mode == 'input_t_adapn_gate':
            self.feature_wise_nets = nn.ModuleList(
                [
                    FeatureNetInputTAdaptN(
                        data_dim=dim,
                        d_model=self.d_model,
                        f_net_num_layers=self.f_net_num_layers,
                        cond_mode=self.cond_mode,
                        is_res=self.is_res,
                        dropout_rate=self.dropout_p,
                    )
                    for dim in dim_data_ls
                ]
            )
        else:
            raise NotImplementedError

        # to project the time step
        self.time_emb_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        if init_weights == 'default':
            self.initialize_weights()

    def forward(self, x, time_step, y, y_mask=None):
        # prepare the conditional embeddings for each feature wise net
        y_embedded = self.cond_embedding_net(y)
        cond_embs = []
        # get the attention values for each features all together
        for attn_block in self.attn_blocks:
            # send into attention blocks to get feature wise attention
            # (bs, #features, d_model)
            cond_emb = attn_block(y_embedded, y_mask)
            cond_embs.append(cond_emb)
        # separate the attention values for each feature
        f_attn_collection = [[None for _ in range(self.f_net_num_layers)] for _ in range(len(self.dim_data_ls))]
        for n_layer, cond_emb in enumerate(cond_embs):
            feature_wise_cond_emb = torch.split(cond_emb, 1, dim=1)
            for f_attn_ls, attn in zip(f_attn_collection, feature_wise_cond_emb):
                f_attn_ls[n_layer] = attn.squeeze(1)

        # prepare the time step embeddings
        time_emb = self.time_emb_proj(self.timestep_embedding(time_step, self.d_model))

        # prepare the xt (diffuse model) part input
        feature_wise_x = torch.split(x, self.dim_data_ls, dim=1)

        outputs = []
        for i, (fx, fcond, fnet) in enumerate(zip(feature_wise_x, f_attn_collection, self.feature_wise_nets)):
            # x_split shape: (batch_size, dim_i)
            # cond_split shape: (batch_size, 1, d_model)
            out = fnet(fx, time_emb, fcond)  # Shape: (batch_size, dim_i)
            outputs.append(out)

        ####################################################
        # Concatenate all outputs
        # Shape: (batch_size, sum(self.dim_data_ls))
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
                torch.nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_xavier_init)
        for net in self.feature_wise_nets:
            for block in net.ff_net:
                if hasattr(block, 'cond_proj'):
                    linear = block.cond_proj[1]
                    nn.init.uniform_(linear.weight, -1e-4, 1e-4)
                    # nn.init.zeros_(linear.weight)
                    nn.init.zeros_(linear.bias)
        # self.time_emb_proj.apply(_kaiming_init)
        # for attn_block in self.attn_blocks:
        #     attn_block.apply(_kaiming_init)

    def timestep_embedding(self, timesteps, dim, max_period=10000):
        # sinusoidal timestep embeddings.
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
            device=timesteps.device
        )
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding
