import torch
import torch.nn.functional as F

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
        cond_drop_prob=0.0,
        guidance_scale=1.0,
        num_pos=None,
    ):
        self.denoise_fn_model = denoise_fn_model
        self.time_steps = time_steps
        self.objective = objective
        # the dataset's per-column slice boundaries within a concatenated row,
        # used to drop the loss on entirely-missing (all-[PAD]) columns
        self.col_offsets = col_offsets

        if sampling_steps is not None:
            assert sampling_steps <= self.time_steps
        self.sampling_steps = sampling_steps
        self.is_ddim_sampling = self.sampling_steps < self.time_steps if self.sampling_steps is not None else False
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

        device = next(self.denoise_fn_model.parameters()).device
        self.diffusion = GaussianDiffusion(time_steps, scheduler, objective, device)

        # num_pos: (sample_len,) bool or None, the single slot of every numerical column. Its
        # x0 is [v, 0, ..., 0] with v the normalized value, and only channel 0 is in the loss,
        # as one element like any element of a char position; None or all False keeps the
        # char-only path
        self.num_pos = None
        self.num_elem_mask = None
        if num_pos is not None and bool(torch.as_tensor(num_pos).any()):
            vocab_size = self.denoise_fn_model.vocab_size
            self.num_pos = torch.as_tensor(num_pos, dtype=torch.bool, device=device)
            # (sample_len, vocab_size), False at channels 1.. of the numerical slots
            channel0 = torch.arange(vocab_size, device=device) == 0
            self.num_elem_mask = ~self.num_pos[:, None] | channel0

    def _x_start(self, char_onehot, num_vals):
        # clean x0: the one-hot chars, with each numerical slot holding [v, 0, ..., 0]
        if self.num_pos is None:
            return char_onehot
        num_x0 = F.pad(num_vals.unsqueeze(-1).to(char_onehot.dtype), (0, char_onehot.shape[-1] - 1))
        return torch.where(self.num_pos[:, None], num_x0, char_onehot)

    def sample_time(self, b, device):
        return torch.randint(0, self.time_steps, (b,), device=device).long()

    def _column_active(self, char_mask):
        # char_mask: (bs, sample_len). A column is active for a row iff any of
        # its positions holds a real char; broadcast that back over the column's
        # whole slice so trailing [PAD] inside a kept column still counts.
        active = torch.zeros_like(char_mask)
        for start, end in zip(self.col_offsets[:-1], self.col_offsets[1:]):
            active[:, start:end] = char_mask[:, start:end].any(dim=1, keepdim=True)
        return active

    def column_present(self, char_mask):
        # char_mask: (bs, sample_len) -> (n_cols,) bool, whether each column holds
        # a real char anywhere in the batch
        return torch.stack([char_mask[:, start:end].any() for start, end in zip(self.col_offsets[:-1], self.col_offsets[1:])])

    def loss(
        self,
        char_onehot,
        char_ids,
        char_mask,
        weighted_loss=False,
        col_weights=None,
        return_col_loss=False,
        num_vals=None,
    ):
        # char_onehot: (bs, sample_len, vocab_size), clean x0
        # char_ids:    (bs, sample_len), clean conditioning ids
        # char_mask:   (bs, sample_len), False at [PAD] / missing cells
        # col_weights: (n_cols,) or None, per-column weights on top of the per-position
        #              weighting (see model.dynamic_col_weight); None == all ones
        # num_vals:    (bs, sample_len), normalized values at the numerical slots (see _x_start)
        char_onehot = self._x_start(char_onehot, num_vals)
        t = self.sample_time(char_onehot.shape[0], char_onehot.device)

        noise = torch.randn_like(char_onehot)
        x_t = self.diffusion.q_sample(x_start=char_onehot, t=t, noise=noise)
        null_cond_mask = None
        if self.cond_drop_prob > 0:
            null_cond_mask = torch.rand(char_onehot.shape[0], device=char_onehot.device) < self.cond_drop_prob
        model_out = self.denoise_fn_model(char_ids, char_mask, x_t, t, null_cond_mask, num_vals)

        loss = self.diffusion.loss_terms(model_out, char_onehot, x_t, noise, t, weighted_loss=weighted_loss)

        # only drop the loss from empty/nan columns (char_mask all False across
        # that column); within a kept column every position contributes, [PAD] included
        loss_mask = self._column_active(char_mask)[..., None].expand_as(loss)
        if self.num_elem_mask is not None:
            # numerical slots: channel 0 only, a single element
            loss_mask = loss_mask & self.num_elem_mask

        # per-column sums over that column's active cells in the batch; counts are
        # clamped to 1 below to dodge div-by-zero for columns inactive in this batch,
        # which is harmless since their summed numerator is 0 too
        col_sums, col_counts = [], []
        for start, end in zip(self.col_offsets[:-1], self.col_offsets[1:]):
            col_mask = loss_mask[:, start:end]
            col_sums.append((loss[:, start:end] * col_mask).sum())
            col_counts.append(col_mask.sum())
        col_sums, col_counts = torch.stack(col_sums), torch.stack(col_counts)

        # equal weight per position, which weights each column by its padded width;
        # dynamic column weights, if any, scale each column's summed loss on top. The
        # clamp replaces branching on an all-empty batch to avoid a GPU->CPU sync; such
        # a batch still yields 0 since every numerator is 0 too
        weighted_col_sums = col_sums if col_weights is None else col_sums * col_weights
        total_loss = weighted_col_sums.sum() / col_counts.sum().clamp(min=1)

        if not return_col_loss:
            return total_loss, None, None, None

        # the unweighted total (ignoring col_weights, so the shifting dynamic weights
        # can't fake a plateau or improvement for the lr scheduler) and each column's
        # mean over its active positions, which drives the dynamic weighting. Detached
        # and kept on-device so the caller can accumulate over many steps with a single
        # sync at report time. col_present is returned too so the dynamic column
        # weighting can reuse it instead of recomputing it outside the compiled loss
        plain_total_loss = col_sums.sum() / col_counts.sum().clamp(min=1)
        col_loss = col_sums / col_counts.clamp(min=1)
        return total_loss, plain_total_loss.detach(), col_loss.detach(), self.column_present(char_mask)

    def _init_x_t(self, char_ids):
        # x_t at the start of sampling is drawn ~ N(0, I), independent of char_ids
        bs, sample_len = char_ids.shape
        return torch.randn((bs, sample_len, self.denoise_fn_model.vocab_size), device=char_ids.device)

    def _model_out(self, char_ids, char_mask, x_t, t, num_vals=None):
        if self.guidance_scale == 1:
            return self.denoise_fn_model(char_ids, char_mask, x_t, t, num_vals=num_vals)

        # conditional and unconditional passes in one forward over a doubled batch
        bs = char_ids.shape[0]
        null_cond_mask = torch.arange(2 * bs, device=char_ids.device) >= bs
        model_out = self.denoise_fn_model(
            char_ids.repeat(2, 1),
            char_mask.repeat(2, 1),
            x_t.repeat(2, 1, 1),
            t.repeat(2),
            null_cond_mask,
            None if num_vals is None else num_vals.repeat(2, 1),
        )
        cond_out, uncond_out = model_out.chunk(2)
        return uncond_out + self.guidance_scale * (cond_out - uncond_out)

    @torch.no_grad()
    def sample(self, char_ids, char_mask, num_vals=None):
        # num_vals: (bs, sample_len), normalized dirty values at the numerical slots (the
        # condition); the returned x_t holds the predicted ones in channel 0 of those slots
        if self.is_ddim_sampling:
            return self.ddim_sample(char_ids, char_mask, num_vals)

        device = char_ids.device
        x_t = self._init_x_t(char_ids)

        for t in reversed(range(self.time_steps)):
            t_extend = torch.full((char_ids.shape[0],), t, device=device, dtype=torch.long)
            model_out = self._model_out(char_ids, char_mask, x_t, t_extend, num_vals)
            x_t, _ = self.diffusion.p_sample(model_out=model_out, x_t=x_t, t=t)

        return x_t

    @torch.no_grad()
    def ddim_sample(self, char_ids, char_mask, num_vals=None):
        device = char_ids.device

        times = torch.linspace(-1, self.time_steps - 1, steps=self.sampling_steps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        x_t = self._init_x_t(char_ids)

        for time, time_next in time_pairs:
            t_extend = torch.full((char_ids.shape[0],), time, device=device, dtype=torch.long)
            model_out = self._model_out(char_ids, char_mask, x_t, t_extend, num_vals)
            x_t, _ = self.diffusion.ddim_step(model_out, x_t, time, time_next, eta=self.ddim_eta)

        return x_t
