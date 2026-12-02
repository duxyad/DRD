import torch

from model.diffusion_schedule import extract, get_named_beta_schedule


class GaussianDiffusion:
    """
    Pure Gaussian diffusion framework: beta/alpha schedules and the forward
    (q) / reverse (p) process math. No model, loss-weighting, or tracking
    utilities live here.
    """

    def __init__(self, time_steps, scheduler, objective, device):
        self.time_steps = time_steps
        self.objective = objective

        # compute in float64 to avoid precision loss, cast to float32 only when moving to device
        alphas = 1.0 - get_named_beta_schedule(scheduler, time_steps, alpha_bar_is_variance=True)
        alphas = torch.tensor(alphas, dtype=torch.float64)
        betas = 1.0 - alphas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0], dtype=torch.float64), alphas_cumprod[:-1]])

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_log_variance_clipped = torch.log(
            torch.cat([posterior_variance[1].unsqueeze(0), posterior_variance[1:]])
        )
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        self.alphas = alphas.float().to(device)
        self.betas = betas.float().to(device)
        self.alphas_cumprod = alphas_cumprod.float().to(device)
        self.alphas_cumprod_prev = alphas_cumprod_prev.float().to(device)
        self.sqrt_alphas_cumprod = sqrt_alphas_cumprod.float().to(device)
        self.sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.float().to(device)
        self.sqrt_recip_alphas_cumprod = sqrt_recip_alphas_cumprod.float().to(device)
        self.sqrt_recipm1_alphas_cumprod = sqrt_recipm1_alphas_cumprod.float().to(device)

        self.posterior_variance = posterior_variance.float().to(device)
        self.posterior_log_variance_clipped = posterior_log_variance_clipped.float().to(device)
        self.posterior_mean_coef1 = posterior_mean_coef1.float().to(device)
        self.posterior_mean_coef2 = posterior_mean_coef2.float().to(device)

    def q_mean_variance(self, x_start, x_t, t):
        """
        for the q(xt-1|xt,x0)
        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / extract(
            self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        )

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def SNR(self, t):
        """
        Compute the signal-to-noise ratio for a single timestep.
        """
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])

    def model_predictions(self, model_out, x_t, t):
        if self.objective == 'noise':
            pred_noise = model_out
            pred_x_start = self.predict_start_from_noise(x_t, t, pred_noise)
        elif self.objective == 'x0':
            pred_x_start = model_out
            pred_noise = self.predict_noise_from_start(x_t, t, pred_x_start)
        else:
            raise ValueError(f'unknown objective {self.objective}')
        return pred_noise, pred_x_start

    def p_mean_variance(self, model_out, x_t, t):
        _, x_start = self.model_predictions(model_out, x_t, t)
        model_mean, posterior_variance, posterior_log_variance = self.q_mean_variance(x_start=x_start, x_t=x_t, t=t)
        return model_mean, posterior_variance, posterior_log_variance, x_start

    def p_sample(self, model_out, x_t, t):
        t_extend = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(model_out=model_out, x_t=x_t, t=t_extend)

        noise = torch.randn_like(x_t) if t > 0 else 0.0  # no noise if t == 0
        x_t_prev = model_mean + (0.5 * model_log_variance).exp() * noise

        return x_t_prev, x_start

    def ddim_step(self, model_out, x_t, time, time_next, eta=0.0):
        t_extend = torch.full((x_t.shape[0],), time, device=x_t.device, dtype=torch.long)
        pred_noise, pred_x_start = self.model_predictions(model_out, x_t, t_extend)

        if time_next < 0:
            return pred_x_start, pred_x_start

        alpha = self.alphas_cumprod[time]
        alpha_next = self.alphas_cumprod[time_next]

        sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
        c = (1 - alpha_next - sigma**2).sqrt()

        noise = torch.randn_like(x_t)
        x_t_next = pred_x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

        return x_t_next, pred_x_start

    @torch.no_grad()
    def ddim_sample(self, model_fn, sample_size, batch_size, device, sampling_steps, eta=0.0):
        """
        model_fn: callable (x_t, t) -> model_out, wrapping whatever denoise
        model and conditioning the caller wants to drive the process with.
        """
        times = torch.linspace(
            -1, self.time_steps - 1, steps=sampling_steps + 1
        )  # [-1, 0, 1, 2, ..., T-1] when sampling_steps == time_steps
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))  # [(T-1, T-2), (T-2, T-3), ..., (1, 0), (0, -1)]

        x_t = torch.randn((batch_size, sample_size), device=device)
        for time, time_next in time_pairs:
            t_extend = torch.full((batch_size,), time, device=device, dtype=torch.long)
            model_out = model_fn(x_t, t_extend)
            x_t, _ = self.ddim_step(model_out, x_t, time, time_next, eta=eta)

        return x_t

    def loss_terms(self, model_out, x_start, x_t, noise, t, weighted_loss=False):
        """
        Compute the per-element loss given an already-sampled x_t (and the noise that
        produced it) plus the model's prediction on it. Split out from loss() so callers
        that need to drive the model forward pass themselves (e.g. to share it across
        multiple diffusion processes) can supply x_t/model_out directly instead of going
        through loss()'s model_fn hook. Returns the unaggregated per-element loss tensor;
        masking and summation are the caller's responsibility.
        """
        if self.objective == 'noise':
            target = noise
        elif self.objective == 'x0':
            target = x_start
        else:
            raise ValueError(f'unknown objective {self.objective}')

        se = (model_out - target) ** 2

        if weighted_loss:
            # per-timestep weights are (bs,); reshape to (bs, 1, ..., 1) so they
            # broadcast along the batch dim for inputs of any rank
            batch_shape = (-1,) + (1,) * (se.ndim - 1)
            if self.objective == 'x0':
                loss_terms_weight = self.SNR(t - 1) - self.SNR(t)
                loss_terms_weight = torch.where(t == 0, 1.0, loss_terms_weight)
                loss = se
            else:  # noise
                loss_terms_weight = (1 - self.alphas[t]) ** 2 / (
                    2.0 * self.posterior_variance[t] ** 2 * self.alphas[t] * (1 - self.alphas_cumprod[t])
                )
                loss_terms_weight = torch.where(t == 0, 1.0, loss_terms_weight)
                likelihood = (x_start - self.predict_start_from_noise(x_t, t, model_out)) ** 2 / 2.0
                loss = torch.where((t == 0).view(batch_shape), likelihood, se)
            loss = loss * loss_terms_weight.view(batch_shape)
        else:
            loss = se

        return loss
