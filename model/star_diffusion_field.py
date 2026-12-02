import torch

from model.guaussian_diffusion import GaussianDiffusion
from model.multinomial_diffusion import MultinomialDiffusion


def sperate_num_cat_repr(x: torch.Tensor, dim_ls: list[int], num_cols_index: list[int], cat_cols_index: list[int]):
    """
    Split a 2D tensor into numerical and categorical subtensors and retain their dimensions
    """
    # Validate input dimensions
    assert x.dim() == 2, 'Input tensor must be 2D'
    # Validate indices
    assert set(num_cols_index + cat_cols_index) == set(range(len(dim_ls))), 'Indices must be within dim_ls range'

    # Calculate cumulative sums for splitting positions
    cum_dims = [0] + [sum(dim_ls[: i + 1]) for i in range(len(dim_ls))]

    # Extract numerical columns and dimensions
    num_tensors = []
    num_dims = []
    for idx in sorted(num_cols_index):
        start_idx = cum_dims[idx]
        end_idx = cum_dims[idx + 1]
        num_tensors.append(x[:, start_idx:end_idx])
        num_dims.append(dim_ls[idx])

    # Extract categorical columns and dimensions
    cat_tensors = []
    cat_dims = []
    for idx in sorted(cat_cols_index):
        start_idx = cum_dims[idx]
        end_idx = cum_dims[idx + 1]
        cat_tensors.append(x[:, start_idx:end_idx])
        cat_dims.append(dim_ls[idx])

    # Concatenate the tensors if they exist
    num_tensor = torch.cat(num_tensors, dim=1) if num_tensors else torch.empty(x.size(0), 0)
    cat_tensor = torch.cat(cat_tensors, dim=1) if cat_tensors else torch.empty(x.size(0), 0)

    return num_tensor, cat_tensor, num_dims, cat_dims


def combine_num_cat_repr(
    num_tensor: torch.Tensor,
    cat_tensor: torch.Tensor,
    num_cols_index: list[int],
    cat_cols_index: list[int],
    num_dims: list[int],
    cat_dims: list[int],
):
    """
    Combine numerical and categorical tensors back to original order
    """
    # Validate dimensions
    assert num_tensor.size(1) == sum(num_dims), "Numerical tensor dimensions don't match"
    assert cat_tensor.size(1) == sum(cat_dims), "Categorical tensor dimensions don't match"

    # Split numerical and categorical tensors according to their dimensions
    num_splits = []
    num_start = 0
    for dim in num_dims:
        num_splits.append(num_tensor[:, num_start : num_start + dim])
        num_start += dim

    cat_splits = []
    cat_start = 0
    for dim in cat_dims:
        cat_splits.append(cat_tensor[:, cat_start : cat_start + dim])
        cat_start += dim

    # Create a list of (index, tensor) pairs
    all_splits = [(idx, tensor) for idx, tensor in zip(num_cols_index, num_splits)]
    all_splits.extend([(idx, tensor) for idx, tensor in zip(cat_cols_index, cat_splits)])

    # Sort by original index and extract only the tensors
    sorted_tensors = [x[1] for x in sorted(all_splits, key=lambda x: x[0])]

    # Concatenate all tensors in the correct order
    return torch.cat(sorted_tensors, dim=1)


def aggregate_masked_loss(loss: torch.Tensor, mask: torch.Tensor = None):
    """
    Apply the element mask and reduce an unaggregated per-element loss tensor
    (as returned by GaussianDiffusion/MultinomialDiffusion loss_terms/loss) to
    its mean. The same mask is used both to zero out masked-out elements and
    to count the number of valid loss units; when there are no valid units,
    the mean is 0 rather than dividing by zero.
    """
    if mask is not None:
        loss = loss * mask
        n_loss_unit = mask.sum()
    else:
        n_loss_unit = loss.numel()

    if n_loss_unit == 0:
        return torch.zeros((), device=loss.device, dtype=loss.dtype)
    return loss.sum() / n_loss_unit


class StarDiffusion:
    def __init__(
        self,
        denoise_fn_model,
        time_steps,
        scheduler,
        objective,
        sampling_steps=None,
    ):
        self.denoise_fn_model = denoise_fn_model
        self.time_steps = time_steps
        self.scheduler = scheduler
        self.objective = objective

        if sampling_steps is not None:
            assert sampling_steps <= self.time_steps
        self.sampling_steps = sampling_steps
        self.is_ddim_sampling = self.sampling_steps < self.time_steps if self.sampling_steps is not None else False
        # todo: maybe test non-zero eta?
        self.ddim_eta = 0

        device = next(self.denoise_fn_model.parameters()).device

        self.gaussian = GaussianDiffusion(time_steps, scheduler, objective, device)
        self.multinomial = MultinomialDiffusion(time_steps, scheduler, device)

    def sample_time(self, b, device, method='uniform'):
        if method == 'importance':
            if not (self.Lt_count > 10).all():
                return self.sample_time(b, device, method='uniform')
            Lt_sqrt = torch.sqrt(self.Lt_history + 1e-10) + 0.0001
            Lt_sqrt[0] = Lt_sqrt[1]  # Overwrite decoder term with L1.
            pt_all = (Lt_sqrt / Lt_sqrt.sum()).to(device)
            t = torch.multinomial(pt_all, num_samples=b, replacement=True).to(device)
            pt = pt_all.gather(dim=0, index=t)
            return t, pt
        elif method == 'uniform':
            t = torch.randint(0, self.time_steps, (b,), device=device).long()
            pt = torch.ones_like(t).float() / self.time_steps
            return t, pt
        else:
            raise ValueError

    def loss(
        self,
        x,
        num_cols_index,
        cat_cols_index,
        cat_model,
        dim_ls,
        cond,
        x_mask=None,
        cond_mask=None,
        mask_nan_input=True,
        weighted_loss=False,
    ):
        assert cat_model in ['gaussian', 'multinomial']

        t, pt = self.sample_time(x.shape[0], x.device, 'uniform')

        res_dict = {}

        if cat_model == 'multinomial':
            x_num, x_cat, num_dims_ls, cat_dims_ls = sperate_num_cat_repr(x, dim_ls, num_cols_index, cat_cols_index)
            # NOTE: cond_mask is one column for one feature, so use [1]*cond_mask.shape[1] instead of dim_ls
            _, cond_mask_cat, _, _ = sperate_num_cat_repr(
                cond_mask, [1] * cond_mask.shape[1], num_cols_index, cat_cols_index
            )
            x_mask_num, _, _, _ = sperate_num_cat_repr(x_mask, dim_ls, num_cols_index, cat_cols_index)

            # each diffusion process samples its own x_t from its own x0, but the
            # denoise model attends jointly over num+cat columns, so both x_t's are
            # combined into a single shared forward pass below rather than going
            # through gaussian.loss/multinomial.loss (which would each drive their own call).
            if num_dims_ls:
                noise_num = torch.randn_like(x_num)
                x_t_num = self.gaussian.q_sample(x_start=x_num, t=t, noise=noise_num)
            else:
                noise_num = None
                x_t_num = torch.empty(x.size(0), 0, device=x.device)

            if cat_dims_ls:
                log_x_start_cat = torch.log(x_cat.float().clamp(min=1e-30))
                log_x_t_cat = self.multinomial.q_sample(log_x_start=log_x_start_cat, t=t, dims_ls=cat_dims_ls)
            else:
                log_x_start_cat = None
                log_x_t_cat = torch.empty(x.size(0), 0, device=x.device)

            x_t = combine_num_cat_repr(x_t_num, log_x_t_cat, num_cols_index, cat_cols_index, num_dims_ls, cat_dims_ls)
            # when cond_mask is passed in, in the attention block of the star net,
            # the attention to the nan columns will be masked as -INF
            model_out, feature_dim_ls = self.denoise_fn_model(x_t, t, cond, cond_mask if mask_nan_input else None)
            assert not torch.isnan(model_out).any(), 'model_out contains NaN values, check!'
            assert feature_dim_ls == dim_ls
            model_out_num, model_out_cat, _, _ = sperate_num_cat_repr(model_out, dim_ls, num_cols_index, cat_cols_index)

            if num_dims_ls:
                num_loss = self.gaussian.loss_terms(
                    model_out_num, x_num, x_t_num, noise_num, t, weighted_loss=weighted_loss
                )
                res_dict['num_mean_loss'] = aggregate_masked_loss(num_loss, x_mask_num)

            if cat_dims_ls:
                cat_loss = self.multinomial.loss_terms(model_out_cat, log_x_start_cat, log_x_t_cat, t, pt, cat_dims_ls)
                res_dict['cat_mean_loss'] = aggregate_masked_loss(cat_loss, cond_mask_cat)
            return res_dict
        elif cat_model == 'gaussian':
            noise = torch.randn_like(x)
            x_t = self.gaussian.q_sample(x_start=x, t=t, noise=noise)
            model_out, feature_dim_ls = self.denoise_fn_model(x_t, t, cond, cond_mask if mask_nan_input else None)
            assert not torch.isnan(model_out).any(), 'model_out contains NaN values, check!'
            assert feature_dim_ls == dim_ls

            loss = self.gaussian.loss_terms(model_out, x, x_t, noise, t, weighted_loss=weighted_loss)
            res_dict['num_mean_loss'] = aggregate_masked_loss(loss, x_mask)
            return res_dict
        else:
            raise NotImplementedError

    @torch.no_grad()
    def sample(
        self, sample_size, cond, num_cols_index, cat_cols_index, cat_model, dim_ls, cond_mask=None, mask_nan_input=True
    ):
        assert cat_model in ['gaussian', 'multinomial']
        assert cat_model == 'gaussian' if self.is_ddim_sampling else True

        if self.is_ddim_sampling:
            return self.ddim_sample(
                sample_size=sample_size, cond=cond, cond_mask=cond_mask, mask_nan_input=mask_nan_input
            )
        else:
            device = cond.device
            n_smaple = cond.shape[0]
            ############################################################
            # get the begining xT under different model
            if cat_model == 'multinomial':
                if num_cols_index:
                    num_sample_size = sum([dim_ls[i] for i in num_cols_index])
                    x_t_num = torch.randn((n_smaple, num_sample_size), device=device)
                else:
                    x_t_num = torch.empty(n_smaple, 0, device=device)
                if cat_cols_index:
                    cat_dims_ls = [dim_ls[i] for i in cat_cols_index]
                    cat_sample_size = sum(cat_dims_ls)
                    uniform_logits = torch.zeros((n_smaple, cat_sample_size), device=device)
                    log_x_t_cat = self.multinomial.log_sample_categorical(uniform_logits, cat_dims_ls)
                else:
                    log_x_t_cat = torch.empty(n_smaple, 0, device=device)

                num_dims_ls = [dim_ls[i] for i in num_cols_index]
                cat_dims_ls = [dim_ls[i] for i in cat_cols_index]
                x_t = combine_num_cat_repr(
                    x_t_num, log_x_t_cat, num_cols_index, cat_cols_index, num_dims_ls, cat_dims_ls
                )
            elif cat_model == 'gaussian':
                x_t_num = torch.randn((cond.shape[0], sample_size), device=device)
                x_t = x_t_num
            ############################################################
            # use the xT to start the backward process
            for t in reversed(range(self.time_steps)):
                t_extend = torch.full((cond.shape[0],), t, device=device, dtype=torch.long)
                model_out, _ = self.denoise_fn_model(
                    x_t,
                    t_extend,
                    cond,
                    cond_mask if mask_nan_input else None,
                )

                if cat_model == 'multinomial':
                    model_out_num, model_out_cat, num_dims_ls, cat_dims_ls = sperate_num_cat_repr(
                        model_out, dim_ls, num_cols_index, cat_cols_index
                    )
                    if num_dims_ls:
                        x_t_num, x_start_pred = self.gaussian.p_sample(model_out=model_out_num, x_t=x_t_num, t=t)
                    else:
                        x_t_num = torch.empty(n_smaple, 0, device=device)

                    if cat_dims_ls:
                        log_x_t_cat = self.multinomial.p_sample(
                            model_out=model_out_cat, log_x_t=log_x_t_cat, t=t_extend, dims_ls=cat_dims_ls
                        )
                    else:
                        log_x_t_cat = torch.empty(n_smaple, 0, device=device)
                    x_t = combine_num_cat_repr(
                        x_t_num, log_x_t_cat, num_cols_index, cat_cols_index, num_dims_ls, cat_dims_ls
                    )
                elif cat_model == 'gaussian':
                    # x_t = torch.randn_like(x_t, device=x_t.device) # for dev test
                    x_t, x_start_pred = self.gaussian.p_sample(model_out=model_out, x_t=x_t, t=t)
            ############################################################
            # todo: Note cat part of the xt is in log space if multinomial model is used
            sample = x_t
            return sample

    @torch.no_grad()
    def ddim_sample(self, sample_size, cond, cond_mask=None, mask_nan_input=True):
        def model_fn(x_t, t):
            model_out, _ = self.denoise_fn_model(x_t, t, cond, cond_mask if mask_nan_input else None)
            return model_out

        return self.gaussian.ddim_sample(
            model_fn,
            sample_size,
            batch_size=cond.shape[0],
            device=cond.device,
            sampling_steps=self.sampling_steps,
            eta=self.ddim_eta,
        )
