import math

import numpy as np


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, alpha_bar_is_variance, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param alpha_bar_is_variance: whether the given alpha_bar follows Gaussian
                      diffusion's convention of defining a variance-scale
                      cumulative product, whose x0 coefficient is
                      sqrt(alpha_bar_t) (True), or whether alpha_bar directly
                      IS the x0 mix-in coefficient itself, as used by
                      multinomial diffusion (Hoogeboom et al., "Argmax Flows
                      and Multinomial Diffusion"), where
                      q(xt|x0) ~ alpha_bar_t * x0 + ... (False). When False,
                      the schedule is discretized on sqrt(alpha_bar) instead,
                      so the resulting cumulative alpha matches the intended
                      coefficient.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        a1 = alpha_bar(t1) if alpha_bar_is_variance else math.sqrt(alpha_bar(t1))
        a2 = alpha_bar(t2) if alpha_bar_is_variance else math.sqrt(alpha_bar(t2))
        betas.append(min(1 - a2 / a1, max_beta))
    return np.array(betas)


def betas_from_linear_variance(steps, variance, max_beta=0.999):
    alpha_bar = 1 - variance
    betas = []
    betas.append(1 - alpha_bar[0])
    for i in range(1, steps):
        betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], max_beta))
    return np.array(betas)


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps, alpha_bar_is_variance):
    """
    https://github.com/openai/guided-diffusion/blob/22e0df8183507e13a7813f8d38d51b072ca1e67c/
    guided_diffusion/gaussian_diffusion.py#L18

    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.

    :param alpha_bar_is_variance: see betas_for_alpha_bar; only affects the 'cosine' schedule.
    """
    if schedule_name == 'linear':
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        assert beta_end < 1, (
            f'beta_end={beta_end} must stay below 1 for num_diffusion_timesteps={num_diffusion_timesteps}'
        )
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == 'linear_var':
        scale = 1
        # start and end here refer to the (1-alpha_bar) var of the 𝑞(𝒙𝑡|𝒙0)=N(𝒙𝑡; 𝛼 ̄𝑡𝒙0,(1−𝛼 ̄𝑡)𝑰)
        # no zero start to guarantee some noise at the beginning
        # todo: when param x0 and step is short, bigger start and smaller end seems benefit
        var_start = scale * 0.0001
        var_end = scale * 1
        return betas_from_linear_variance(
            num_diffusion_timesteps, np.linspace(var_start, var_end, num_diffusion_timesteps, dtype=np.float64)
        )
    elif schedule_name == 'cosine':
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
            # lambda t: ((math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2) - 1) * 0.125 + 1,
            alpha_bar_is_variance=alpha_bar_is_variance,
        )
    else:
        raise NotImplementedError(f'unknown beta schedule: {schedule_name}')


def extract(a, t, x_shape):
    t = t.to(a.device)
    out = a.gather(-1, t)
    while len(out.shape) < len(x_shape):
        out = out[..., None]
    return out.expand(x_shape)
