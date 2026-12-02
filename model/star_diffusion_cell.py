import torch

from model.guaussian_diffusion import GaussianDiffusion


class StarDiffusion:
    def __init__(
        self,
        denoise_fn_model,
        time_steps,
        scheduler,
        objective,
        col_offsets,
        sampling_steps=None,
        corrupt_steps=None,
        cond_drop_prob=0.0,
        guidance_scale=1.0,
    ):
        self.denoise_fn_model = denoise_fn_model
        self.time_steps = time_steps
        self.objective = objective
        # the dataset's per-column slice boundaries within a concatenated row onehot,
        # used to average the loss over each cell's own onehot dims
        self.col_offsets = col_offsets
        col_dims = [end - start for start, end in zip(col_offsets[:-1], col_offsets[1:])]
        # (onehot_dim, n_cols), 1 / n_k on column k's own slice: a matmul with it takes each
        # cell's mean over its column's onehot dims in one kernel instead of one per column
        device = next(self.denoise_fn_model.parameters()).device
        self.col_mean = torch.block_diag(*[torch.full((dim, 1), 1.0 / dim) for dim in col_dims]).to(device)

        if sampling_steps is not None:
            assert sampling_steps <= self.time_steps
        self.sampling_steps = sampling_steps
        self.is_ddim_sampling = self.sampling_steps < self.time_steps if self.sampling_steps is not None else False

        # corrupt_steps counts forward-diffusion steps, same units as time_steps
        # (1..time_steps). None: x_t at the start of sampling is drawn ~ N(0, I),
        # independent of the dirty values. Otherwise: x_t is the dirty onehot
        # forward-diffused by corrupt_steps steps. Only changes how the initial x_t is
        # built; the reverse loop itself (sample/ddim_sample) is unaffected and still
        # runs over the full time_steps / DDIM schedule as before.
        if corrupt_steps is not None:
            assert 1 <= corrupt_steps <= self.time_steps
        self.corrupt_steps = corrupt_steps
        # classifier-free guidance. Training: each row's whole condition is dropped (every
        # cross-attention layer gives its learned null_value instead) with prob
        # cond_drop_prob (0 disables). Sampling: the
        # model output is uncond + guidance_scale * (cond - uncond); since x0 and noise are
        # affine in each other for a fixed (x_t, t) with weights summing to 1, the same
        # formula holds for either objective. guidance_scale == 1 is the plain conditional
        # model and skips the unconditional pass
        assert 0 <= cond_drop_prob < 1, f'cond_drop_prob ({cond_drop_prob}) must be in [0, 1)'
        assert guidance_scale == 1 or getattr(denoise_fn_model, 'cfg_enabled', False), (
            f'guidance_scale {guidance_scale} != 1 requires a model trained with cond_drop_prob > 0'
        )
        self.cond_drop_prob = cond_drop_prob
        self.guidance_scale = guidance_scale
        # todo: maybe test non-zero eta?
        self.ddim_eta = 0

        self.diffusion = GaussianDiffusion(time_steps, scheduler, objective, device)

    def sample_time(self, b, device):
        return torch.randint(0, self.time_steps, (b,), device=device).long()

    def _to_onehot(self, value_ids, cell_mask):
        # same encoding as lib.tabular_data_cell.TabularCellDataset.to_onehot: a 1 at every
        # valid cell's global id, NaN cells (id == onehot_dim) all zero
        onehot_dim = self.col_offsets[-1]
        onehot = torch.zeros((value_ids.shape[0], onehot_dim + 1), device=value_ids.device)
        onehot.scatter_(1, value_ids, cell_mask.float())
        return onehot[:, :onehot_dim]

    def loss(
        self,
        cell_onehot,
        value_ids,
        cell_mask,
        weighted_loss=False,
        col_weights=None,
        return_col_loss=False,
    ):
        # cell_onehot: (bs, onehot_dim), clean x0
        # value_ids:   (bs, n_cols), clean conditioning global value ids
        # cell_mask:   (bs, n_cols), False at NaN cells
        # col_weights: (n_cols,) or None, per-column weights on top of the per-cell
        #              weighting (see model.dynamic_col_weight); None == all ones
        t = self.sample_time(cell_onehot.shape[0], cell_onehot.device)

        noise = torch.randn_like(cell_onehot)
        x_t = self.diffusion.q_sample(x_start=cell_onehot, t=t, noise=noise)
        null_cond_mask = None
        if self.cond_drop_prob > 0:
            null_cond_mask = torch.rand(cell_onehot.shape[0], device=cell_onehot.device) < self.cond_drop_prob
        model_out = self.denoise_fn_model(value_ids, cell_mask, x_t, t, null_cond_mask)

        loss = self.diffusion.loss_terms(model_out, cell_onehot, x_t, noise, t, weighted_loss=weighted_loss)

        # each cell's loss is the mean over its own column's onehot dims, so every cell
        # weighs the same however many values its column has; NaN cells are dropped
        cell_loss = loss @ self.col_mean.to(loss.dtype)
        cell_loss = cell_loss * cell_mask

        # per-column sums over that column's valid cells in the batch; counts are
        # clamped to 1 below to dodge div-by-zero for columns all-NaN in this batch,
        # which is harmless since their summed numerator is 0 too
        col_sums = cell_loss.sum(dim=0)
        col_counts = cell_mask.sum(dim=0)

        # equal weight per cell; dynamic column weights, if any, scale each column's
        # summed loss on top. The clamp replaces branching on an all-NaN batch to avoid
        # a GPU->CPU sync; such a batch still yields 0 since every numerator is 0 too
        weighted_col_sums = col_sums if col_weights is None else col_sums * col_weights
        total_loss = weighted_col_sums.sum() / col_counts.sum().clamp(min=1)

        if not return_col_loss:
            return total_loss, None, None, None

        # the unweighted total (ignoring col_weights, so the shifting dynamic weights
        # can't fake a plateau or improvement for the lr scheduler) and each column's
        # mean over its valid cells, which drives the dynamic weighting. Detached and
        # kept on-device so the caller can accumulate over many steps with a single
        # sync at report time. col_present is returned too so the dynamic column
        # weighting can reuse it instead of recomputing it outside the compiled loss
        plain_total_loss = col_sums.sum() / col_counts.sum().clamp(min=1)
        col_loss = col_sums / col_counts.clamp(min=1)
        return total_loss, plain_total_loss.detach(), col_loss.detach(), cell_mask.any(dim=0)

    def _init_x_t(self, value_ids, cell_mask):
        bs = value_ids.shape[0]
        if self.corrupt_steps is None:
            return torch.randn((bs, self.denoise_fn_model.onehot_dim), device=value_ids.device)

        cell_onehot = self._to_onehot(value_ids, cell_mask)
        t = torch.full((bs,), self.corrupt_steps - 1, device=value_ids.device, dtype=torch.long)
        return self.diffusion.q_sample(x_start=cell_onehot, t=t)

    def _model_out(self, value_ids, cell_mask, x_t, t):
        if self.guidance_scale == 1:
            return self.denoise_fn_model(value_ids, cell_mask, x_t, t)

        # conditional and unconditional passes in one forward over a doubled batch
        bs = value_ids.shape[0]
        null_cond_mask = torch.arange(2 * bs, device=value_ids.device) >= bs
        model_out = self.denoise_fn_model(
            value_ids.repeat(2, 1), cell_mask.repeat(2, 1), x_t.repeat(2, 1), t.repeat(2), null_cond_mask
        )
        cond_out, uncond_out = model_out.chunk(2)
        return uncond_out + self.guidance_scale * (cond_out - uncond_out)

    @torch.no_grad()
    def sample(self, value_ids, cell_mask):
        if self.is_ddim_sampling:
            return self.ddim_sample(value_ids, cell_mask)

        device = value_ids.device
        x_t = self._init_x_t(value_ids, cell_mask)

        for t in reversed(range(self.time_steps)):
            t_extend = torch.full((value_ids.shape[0],), t, device=device, dtype=torch.long)
            model_out = self._model_out(value_ids, cell_mask, x_t, t_extend)
            x_t, _ = self.diffusion.p_sample(model_out=model_out, x_t=x_t, t=t)

        return x_t

    @torch.no_grad()
    def ddim_sample(self, value_ids, cell_mask):
        device = value_ids.device

        times = torch.linspace(-1, self.time_steps - 1, steps=self.sampling_steps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        x_t = self._init_x_t(value_ids, cell_mask)

        for time, time_next in time_pairs:
            t_extend = torch.full((value_ids.shape[0],), time, device=device, dtype=torch.long)
            model_out = self._model_out(value_ids, cell_mask, x_t, t_extend)
            x_t, _ = self.diffusion.ddim_step(model_out, x_t, time, time_next, eta=self.ddim_eta)

        return x_t
