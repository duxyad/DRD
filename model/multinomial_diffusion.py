import torch
import torch.nn.functional as F

from model.diffusion_schedule import extract, get_named_beta_schedule


def log_add_exp(a, b):
    maximum = torch.max(a, b)
    return maximum + torch.log(torch.exp(a - maximum) + torch.exp(b - maximum))


def log_1_min_a(a):
    return torch.log(1 - a.exp() + 1e-40)


def index_to_log_onehot(x, dims_ls):
    onehots = []
    for i in range(len(dims_ls)):
        onehots.append(F.one_hot(x[:, i], dims_ls[i]))

    x_onehot = torch.cat(onehots, dim=1)
    log_onehot = torch.log(x_onehot.float().clamp(min=1e-30))
    return log_onehot


# @torch.jit.script
# def log_sub_exp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
#     m = torch.maximum(a, b)
#     return torch.log(torch.exp(a - m) - torch.exp(b - m)) + m


# @torch.jit.script
# def sliced_logsumexp(x, slices):
#     lse = torch.logcumsumexp(torch.nn.functional.pad(x, [1, 0, 0, 0], value=-float('inf')), dim=-1)

#     slice_starts = slices[:-1]
#     slice_ends = slices[1:]

#     slice_lse = log_sub_exp(lse[:, slice_ends], lse[:, slice_starts])
#     slice_lse_repeated = torch.repeat_interleave(slice_lse, slice_ends - slice_starts, dim=-1)
#     return slice_lse_repeated


def sliced_sum(x, dims_ls):
    # DXY: sum each column's per-category slice of x down to a single value,
    # turning a [batch, sum(dims_ls)] tensor into a [batch, len(dims_ls)] tensor.
    outs = []
    current_idx = 0
    for d in dims_ls:
        outs.append(x[:, current_idx : current_idx + d].sum(dim=1, keepdim=True))
        current_idx += d
    return torch.cat(outs, dim=1)


def sliced_logsumexp(x, slices):
    # DXY: per-slice logsumexp computed directly (each slice subtracts its own local
    # max), instead of a logcumsumexp-then-subtract trick. That trick takes the
    # difference of two cumulative logsumexp values, which catastrophically cancels
    # to exactly 0 (-> log(0) = -inf) once the running cumulative sum grows large
    # relative to a later slice's own magnitude, even though every input is finite —
    # that spurious -inf later flips to +inf and poisons the loss with NaN.
    slice_starts = slices[:-1].tolist()
    slice_ends = slices[1:].tolist()

    slice_lse_ls = [torch.logsumexp(x[:, s:e], dim=-1, keepdim=True) for s, e in zip(slice_starts, slice_ends)]
    slice_widths = [e - s for s, e in zip(slice_starts, slice_ends)]
    slice_lse_repeated = torch.cat([lse.expand(-1, w) for lse, w in zip(slice_lse_ls, slice_widths)], dim=-1)
    return slice_lse_repeated


def multinomial_kl(log_prob1, log_prob2):
    kl = log_prob1.exp() * (log_prob1 - log_prob2)
    return kl


def log_nll_categorical(log_x_start, log_prob):
    return log_x_start.exp() * log_prob


class MultinomialDiffusion:
    """
    Pure multinomial (categorical) diffusion framework: the log-space forward
    (q) / reverse (p) process math and the variational-bound loss terms it's
    naturally expressed in. No model, dynamic loss-weighting, or tracking
    utilities live here.
    """

    def __init__(self, time_steps, scheduler, device):
        self.time_steps = time_steps

        alphas = 1.0 - get_named_beta_schedule(scheduler, time_steps, alpha_bar_is_variance=False)
        alphas = torch.tensor(alphas, dtype=torch.float64)

        log_alpha = torch.log(alphas)
        log_cumprod_alpha = torch.cumsum(log_alpha, dim=0)
        log_1_min_alpha = log_1_min_a(log_alpha)
        log_1_min_cumprod_alpha = log_1_min_a(log_cumprod_alpha)

        self.log_alpha = log_alpha.float().to(device)
        self.log_cumprod_alpha = log_cumprod_alpha.float().to(device)
        self.log_1_min_alpha = log_1_min_alpha.float().to(device)
        self.log_1_min_cumprod_alpha = log_1_min_cumprod_alpha.float().to(device)

        # todo: other choice is 'direct', used in multinomial diffusion
        self.parametrization = 'x0'

    def q_pred(self, log_x_start, t, dims_ls):
        log_cumprod_alpha_t = extract(self.log_cumprod_alpha, t, log_x_start.shape)
        log_1_min_cumprod_alpha = extract(self.log_1_min_cumprod_alpha, t, log_x_start.shape)

        dims_tensor = torch.tensor(dims_ls)
        dims_ls_expanded = torch.cat([dims_tensor[i].repeat(dims_tensor[i]) for i in range(len(dims_tensor))]).to(
            log_x_start.device
        )

        log_probs = log_add_exp(
            log_x_start + log_cumprod_alpha_t, log_1_min_cumprod_alpha - torch.log(dims_ls_expanded)
        )

        return log_probs

    def q_pred_one_timestep(self, log_x_t, t, dims_ls):
        log_alpha_t = extract(self.log_alpha, t, log_x_t.shape)
        log_1_min_alpha_t = extract(self.log_1_min_alpha, t, log_x_t.shape)

        # alpha_t * E[xt] + (1 - alpha_t) 1 / K
        dims_tensor = torch.tensor(dims_ls)
        dims_ls_expanded = torch.cat([dims_tensor[i].repeat(dims_tensor[i]) for i in range(len(dims_tensor))]).to(
            log_alpha_t.device
        )
        log_probs = log_add_exp(log_x_t + log_alpha_t, log_1_min_alpha_t - torch.log(dims_ls_expanded))

        return log_probs

    def log_sample_categorical(self, logits, dims_ls):
        # DXY: logits are distribution parameters in log space
        full_sample = []
        current_idx = 0
        for i in range(len(dims_ls)):
            one_class_logits = logits[:, current_idx : current_idx + dims_ls[i]]
            current_idx += dims_ls[i]

            uniform = torch.rand_like(one_class_logits)
            gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
            sample = (gumbel_noise + one_class_logits).argmax(dim=1)
            full_sample.append(sample.unsqueeze(1))
        full_sample = torch.cat(full_sample, dim=1)
        log_sample = index_to_log_onehot(full_sample, dims_ls)
        return log_sample

    def q_sample(self, log_x_start, t, dims_ls):
        log_EV_qxt_x0 = self.q_pred(log_x_start, t, dims_ls)
        log_sample = self.log_sample_categorical(log_EV_qxt_x0, dims_ls)
        return log_sample

    def q_posterior(self, log_x_start, log_x_t, t, dims_ls):
        # q(xt-1 | xt, x0) = q(xt | xt-1, x0) * q(xt-1 | x0) / q(xt | x0)
        # where q(xt | xt-1, x0) = q(xt | xt-1).

        t_minus_1 = t - 1
        #  dxy?: there are maybe 0s in the t, replace them
        #  with time step 0, so that they could be processed together
        #  simply with the q_pred function. but they will not be used at the final
        t_minus_1 = torch.where(t_minus_1 < 0, torch.zeros_like(t_minus_1), t_minus_1)
        log_EV_qxtmin_x0 = self.q_pred(log_x_start, t_minus_1, dims_ls)

        num_axes = (1,) * (len(log_x_start.size()) - 1)
        t_broadcast = t.to(log_x_start.device).view(-1, *num_axes) * torch.ones_like(log_x_start)
        log_EV_qxtmin_x0 = torch.where(t_broadcast == 0, log_x_start, log_EV_qxtmin_x0.to(torch.float32))

        # unnormed_logprobs = log_EV_qxtmin_x0 + log q_pred_one_timestep(x_t, t)
        # Note: NOT x_tmin1, which is how the formula is typically used!!!
        # Not very easy to see why this is true. But it is :)
        # DXY?: this is the pi in the tabddpm paper, but in log space
        unnormed_logprobs = log_EV_qxtmin_x0 + self.q_pred_one_timestep(log_x_t, t, dims_ls)

        # DXY?: normalize the distribution parameters of the q (xt−1|xt, x0), but in the log space
        offsets = torch.cat([torch.tensor([0]), torch.tensor(dims_ls).cumsum(0)]).to(unnormed_logprobs.device)
        log_EV_xtmin_given_xt_given_xstart = unnormed_logprobs - sliced_logsumexp(unnormed_logprobs, offsets)
        # DXY: log_EV_xtmin_given_xt_given_xstart[0, 0:dim_of_the_first_feature].exp().sum()==1
        return log_EV_xtmin_given_xt_given_xstart

    def predict_start(self, model_out, dims_ls):
        #  there is actually no "predicting x0" operation here, but log-softmax on the model's output
        assert model_out.size(1) == sum(dims_ls), f'{model_out.size()}'

        log_pred = torch.empty_like(model_out)

        current_idx = 0
        for i in range(len(dims_ls)):
            one_class_logits = model_out[:, current_idx : current_idx + dims_ls[i]]
            log_pred[:, current_idx : current_idx + dims_ls[i]] = F.log_softmax(one_class_logits, dim=1)
            current_idx += dims_ls[i]
        return log_pred

    def p_pred(self, model_out, log_x_t, t, dims_ls):
        if self.parametrization == 'x0':
            log_x_recon = self.predict_start(model_out, dims_ls=dims_ls)
            # DXY: the dis parameters for xt-1, but in log space
            log_model_pred = self.q_posterior(log_x_start=log_x_recon, log_x_t=log_x_t, t=t, dims_ls=dims_ls)
        elif self.parametrization == 'direct':
            log_model_pred = self.predict_start(model_out, dims_ls=dims_ls)
        else:
            raise ValueError
        return log_model_pred

    @torch.no_grad()
    def p_sample(self, model_out, log_x_t, t, dims_ls):
        model_log_prob = self.p_pred(model_out, log_x_t=log_x_t, t=t, dims_ls=dims_ls)
        out = self.log_sample_categorical(model_log_prob, dims_ls)
        return out

    def compute_Lt(self, model_out, log_x_start, log_x_t, t, dims_ls):
        log_true_prob = self.q_posterior(log_x_start=log_x_start, log_x_t=log_x_t, t=t, dims_ls=dims_ls)
        log_model_prob = self.p_pred(model_out, log_x_t=log_x_t, t=t, dims_ls=dims_ls)
        # DXY: log_true_prob[0, 0:dim_of_the_first_feature].exp().sum()==1

        kl = multinomial_kl(log_true_prob, log_model_prob)

        decoder_nll = -log_nll_categorical(log_x_start, log_model_prob)

        mask = (t == torch.zeros_like(t)).float()
        mask = mask.unsqueeze(-1).expand(-1, log_true_prob.shape[-1])
        loss = mask * decoder_nll + (1.0 - mask) * kl

        return loss

    def kl_prior(self, log_x_start, dims_ls):
        b = log_x_start.size(0)
        device = log_x_start.device
        ones = torch.ones(b, device=device).long()

        log_qxT_prob = self.q_pred(log_x_start=log_x_start, t=(self.time_steps - 1) * ones, dims_ls=dims_ls)

        dims_tensor = torch.tensor(dims_ls)
        dims_ls_expanded = torch.cat([dims_tensor[i].repeat(dims_tensor[i]) for i in range(len(dims_tensor))]).to(
            log_x_start.device
        )
        log_half_prob = -torch.log(dims_ls_expanded * torch.ones_like(log_qxT_prob))

        return multinomial_kl(log_qxT_prob, log_half_prob)

    def loss_terms(self, model_out, log_x_start, log_x_t, t, pt, dims_ls):
        """
        Compute the per-column loss given an already-sampled log_x_t and the model's
        prediction on it. Split out from loss() so callers that need to drive the model
        forward pass themselves (e.g. to share it across multiple diffusion processes)
        can supply log_x_t/model_out directly instead of going through loss()'s model_fn
        hook. Returns the per-column loss tensor of shape [batch, len(dims_ls)] (each
        column's per-category terms summed into one value); masking across columns is
        the caller's responsibility.
        """
        kl = self.compute_Lt(model_out, log_x_start, log_x_t, t, dims_ls)
        kl_prior = self.kl_prior(log_x_start, dims_ls)  # compute the KL(q(xT|x0)|q(xT)) part

        kl = sliced_sum(kl, dims_ls)
        kl_prior = sliced_sum(kl_prior, dims_ls)

        # DXY: use pt here to scale up the kl terms (importance sampling,
        #  since kl_prior technically only appears when t=T, and kl represents
        #  terms that are sampled from all the possible time steps;
        #  The pt scaling is not about balancing different loss terms, but rather
        #  about getting an unbiased estimate of the full variational bound)
        vb_loss = kl / pt.unsqueeze(1) + kl_prior
        return vb_loss
