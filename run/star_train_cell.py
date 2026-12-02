import json
import os
import random
import re
import time
from copy import deepcopy

import numpy as np
import torch
import torch._inductor.config
from torch.utils.data import DataLoader
from tqdm import tqdm

from lib.tabular_data_cell import TabularCellDataset
from model.dynamic_col_weight import DynamicColWeight
from model.star_denoise_cell_net import StarCellNet
from model.star_diffusion_cell import StarDiffusion


class Train:
    """
    Cell-level trainer: trains the per-cell denoiser (``StarCellNet``) with the
    Gaussian diffusion wrapper (``StarDiffusion``) on a ``TabularCellDataset``,
    where every cell is one onehot over its column's unique values.
    """

    def __init__(
        self,
        data_path,
        value_vocab_path,
        out_dir,
        trn_step,
        check_interval,
        ckpt_interval,
        lr,
        weight_decay,
        lr_plateau_factor,
        lr_plateau_window,
        lr_plateau_patience,
        lr_plateau_threshold,
        lr_plateau_cooldown,
        lr_plateau_min_lr_ratio,
        batch_size,
        objective,
        scheduler,
        time_step,
        weighted_loss,
        dyn_col_weight_alpha,
        dyn_col_weight_window,
        d_model,
        n_head,
        noisy_n_layers,
        dropout,
        gumbel_temp,
        gate_init_logit,
        l1_attn_weight,
        cond_drop_prob,
        attn_impl,
        compile_mode,
        compute_dtype,
        track_pattern,
        ema_rate,
        device,
        seed,
        num_workers,
    ):
        self.data_path = data_path
        self.value_vocab_path = value_vocab_path
        self.out_dir = out_dir
        self.trn_step = trn_step
        self.check_interval = check_interval
        self.ckpt_interval = ckpt_interval
        self.init_lr = lr
        self.weight_decay = weight_decay
        # ReduceLROnPlateau on the unweighted training loss (ignoring the dynamic column
        # weights), averaged over each window of lr_plateau_window steps; lr_plateau_factor <= 0 disables it
        self.lr_plateau_factor = lr_plateau_factor
        self.lr_plateau_window = lr_plateau_window
        self.lr_plateau_patience = lr_plateau_patience
        self.lr_plateau_threshold = lr_plateau_threshold
        self.lr_plateau_cooldown = lr_plateau_cooldown
        self.lr_plateau_min_lr_ratio = lr_plateau_min_lr_ratio
        assert lr_plateau_factor < 1, f'lr_plateau_factor ({lr_plateau_factor}) must be < 1'
        assert lr_plateau_window >= 1, f'lr_plateau_window ({lr_plateau_window}) must be >= 1'
        self.batch_size = batch_size
        self.objective = objective
        self.scheduler = scheduler
        self.time_step = time_step
        self.weighted_loss = weighted_loss
        # dynamic per-column loss weights (see model.dynamic_col_weight); alpha <= 0
        # disables them, leaving the plain equal column weighting
        self.dyn_col_weight_alpha = dyn_col_weight_alpha
        self.dyn_col_weight_window = dyn_col_weight_window
        self.d_model = d_model
        self.n_head = n_head
        self.noisy_n_layers = noisy_n_layers
        self.dropout = dropout
        self.gumbel_temp = gumbel_temp
        self.gate_init_logit = gate_init_logit
        self.l1_attn_weight = l1_attn_weight
        # classifier-free guidance training, see model.star_diffusion_cell.StarDiffusion
        self.cond_drop_prob = cond_drop_prob
        self.attn_impl = attn_impl
        self.compile_mode = compile_mode
        assert compute_dtype in ('fp32', 'bf16'), f'unknown compute_dtype {compute_dtype!r}'
        self.compute_dtype = compute_dtype
        self.track_pattern = track_pattern
        self.ema_rate = ema_rate
        self.device = device
        self.seed = seed
        self.num_workers = num_workers

        self.create_res_dir()
        self.seed_all(self.seed)
        self.dataset = self.init_dataset()
        self.dataloader = self.init_dataloader()
        self.model = self.init_model()
        self.diff_model = self.init_diff()
        self.ema_denoise_fn_model = self.init_ema_denoise_fn_model()
        self.optimizer = self.init_optimizer()
        self.lr_scheduler = self.init_lr_scheduler()
        self.loss_fn = self.init_loss_fn()
        self.dyn_col_weight = self.init_dyn_col_weight()
        # (step, wall-clock time.time() at which the checkpoint was written)
        self.checkpoints = []
        # snapshots of the shared field gate over training (see do_train), only
        # populated when track_pattern is enabled
        self.gate_hist = []

    # ------------------------------------------------------------------ setup
    def create_res_dir(self):
        if not os.path.exists(self.out_dir):
            os.makedirs(self.out_dir)

    def seed_all(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['PYTHONHASHSEED'] = str(seed)
        # bit-identical reruns: without these, the embedding backward, the
        # memory-efficient sdpa backward and inductor's scatter-add for embedding
        # grads all sum in a varying order. The cuBLAS workspace setting only takes
        # effect if set before the first CUDA matmul.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch._inductor.config.deterministic = True

    def init_dataset(self):
        # length makes one epoch span exactly trn_step batches regardless of row count
        return TabularCellDataset(
            csv_file=self.data_path,
            value_vocab_path=self.value_vocab_path,
            length=self.trn_step * self.batch_size,
        )

    def init_dataloader(self):
        return DataLoader(
            self.dataset,
            num_workers=self.num_workers,
            pin_memory=True,
            batch_size=self.batch_size,
            shuffle=True,
        )

    def init_model(self):
        model = StarCellNet(
            col_offsets=self.dataset.col_offsets,
            d_model=self.d_model,
            n_head=self.n_head,
            noisy_n_layers=self.noisy_n_layers,
            dropout=self.dropout,
            gumbel_temp=self.gumbel_temp,
            gate_init_logit=self.gate_init_logit,
            attn_impl=self.attn_impl,
            cfg_enabled=self.cond_drop_prob > 0,
        )
        return model.to(self.device)

    def init_diff(self):
        return StarDiffusion(
            denoise_fn_model=self.model,
            time_steps=self.time_step,
            scheduler=self.scheduler,
            objective=self.objective,
            col_offsets=self.dataset.col_offsets,
            cond_drop_prob=self.cond_drop_prob,
        )

    def init_ema_denoise_fn_model(self):
        if self.ema_rate <= 0:
            return None
        ema_model = deepcopy(self.diff_model.denoise_fn_model)
        ema_model.requires_grad_(False)
        return ema_model

    def init_loss_fn(self):
        # compile the whole loss (forward + diffusion loss terms) rather than the
        # model, so the model's state_dict keys (checkpoints, EMA) stay unprefixed
        loss_fn = self.diff_model.loss
        if self.compute_dtype == 'bf16':

            def loss_fn(*args, **kwargs):
                # params, grads and optimizer state stay fp32; only the forward runs in bf16
                with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16):
                    return self.diff_model.loss(*args, **kwargs)

        if self.compile_mode == 'none':
            return loss_fn
        return torch.compile(loss_fn, mode=None if self.compile_mode == 'default' else self.compile_mode)

    def init_dyn_col_weight(self):
        if self.dyn_col_weight_alpha <= 0:
            return None
        return DynamicColWeight(
            n_cols=len(self.dataset.col_offsets) - 1,
            alpha=self.dyn_col_weight_alpha,
            window=self.dyn_col_weight_window,
            device=self.device,
        )

    def init_optimizer(self):
        # fused: the whole update in one kernel instead of a handful per param group; with a
        # model this small, the eager optimizer step otherwise costs about as much as fwd + bwd
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.init_lr,
            weight_decay=self.weight_decay,
            fused=torch.device(self.device).type == 'cuda',
        )

    def init_lr_scheduler(self):
        if self.lr_plateau_factor <= 0:
            return None
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=self.lr_plateau_factor,
            patience=self.lr_plateau_patience,
            threshold=self.lr_plateau_threshold,
            cooldown=self.lr_plateau_cooldown,
            min_lr=self.init_lr * self.lr_plateau_min_lr_ratio,
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    @torch.no_grad()
    def ema_update_model(target_params, source_params, rate):
        # targ += (1 - rate) * (src - targ), fused over all params in one call
        torch._foreach_lerp_(list(target_params), list(source_params), 1 - rate)

    CKPT_PATTERN = re.compile(r'^cell_model_step(\d+)\.pt$')

    def save_checkpoint(self, step):
        # the final step can also land on a ckpt_interval boundary; save (and record) it only once
        if self.checkpoints and self.checkpoints[-1][0] == step:
            return
        torch.save(
            self.diff_model.denoise_fn_model.state_dict(), os.path.join(self.out_dir, f'cell_model_step{step}.pt')
        )
        if self.ema_denoise_fn_model is not None:
            torch.save(
                self.ema_denoise_fn_model.state_dict(), os.path.join(self.out_dir, f'cell_model_ema_step{step}.pt')
            )
        self.checkpoints.append((step, time.time()))

    @staticmethod
    def list_checkpoint_steps(out_dir):
        """Steps of the checkpoints already saved in ``out_dir`` (used for --sample-only reruns)."""
        steps = []
        if os.path.isdir(out_dir):
            for fname in os.listdir(out_dir):
                match = Train.CKPT_PATTERN.match(fname)
                if match:
                    steps.append(int(match.group(1)))
        return sorted(steps)

    # ------------------------------------------------------------------ train
    def do_train(self):
        # loss tracking (total + per-column, incl. the progress-bar display),
        # mid-training checkpoints, and the field-gate history are all dev-only
        # diagnostics gated by track_pattern; only the final checkpoint is
        # always saved regardless of the flag
        if self.track_pattern:
            col_names = list(self.dataset.data.columns)
            loss_interval_sum = torch.zeros((), device=self.device)
            col_loss_interval_sum = torch.zeros(len(col_names), device=self.device)
            col_weight_interval_sum = torch.zeros(len(col_names), device=self.device)
            loss_interval_count = 0
            # per-check-interval loss history, dumped to out_dir at the end of training;
            # trn_loss is the loss actually trained on, trn_loss_by_col each column's
            # unweighted mean over its valid cells; trn_lr is the lr the interval's last step was trained with; trn_col_weight
            # holds the dynamic column weights, only when they are enabled
            loss_rec = {
                'trn_iter': [],
                'trn_loss': [],
                'trn_loss_by_col': {col: [] for col in col_names},
                'trn_lr': [],
            }
            if self.dyn_col_weight is not None:
                loss_rec['trn_col_weight'] = {col: [] for col in col_names}

        if self.lr_scheduler is not None:
            # kept on-device, synced once per plateau window
            plateau_loss_sum = torch.zeros((), device=self.device)

        total_steps = len(self.dataloader)
        with tqdm(total=total_steps, desc='Training') as pbar:
            for bi, batch in enumerate(self.dataloader):
                value_ids = batch['value_ids'].to(self.device, non_blocking=True)
                cell_mask = batch['cell_mask'].to(self.device, non_blocking=True)

                # clean x0 the diffusion adds noise to: the concatenated per-column onehots
                cell_onehot = self.dataset.to_onehot(value_ids, cell_mask)

                loss, plain_loss, col_loss, col_present = self.loss_fn(
                    cell_onehot=cell_onehot,
                    value_ids=value_ids,
                    cell_mask=cell_mask,
                    weighted_loss=self.weighted_loss,
                    # the same tensor every step, updated in place, so a compiled loss
                    # sees a static input and never recompiles
                    col_weights=None if self.dyn_col_weight is None else self.dyn_col_weight.weights,
                    return_col_loss=self.track_pattern or self.dyn_col_weight is not None or self.lr_scheduler is not None,
                )

                # L1 penalty on the shared field gate (see model.star_denoise_cell_net.FieldGate),
                # encouraging sparse field-to-field connections; .gate only exists once a forward
                # pass has run and gumbel_temp > 0 (the gate mechanism is enabled)
                total_loss = loss
                if self.l1_attn_weight > 0 and self.gumbel_temp > 0:
                    field_gate = self.model.denoiser.field_gate
                    total_loss = total_loss + self.l1_attn_weight * field_gate.gate.sum()

                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()
                # read before the plateau scheduler below may lower it for the next step
                step_lr = self.optimizer.param_groups[0]['lr']

                # feed the window's mean unweighted loss to the plateau scheduler; a reduction
                # takes effect from the next step on
                if self.lr_scheduler is not None:
                    plateau_loss_sum += plain_loss
                    if (bi + 1) % self.lr_plateau_window == 0:
                        self.lr_scheduler.step((plateau_loss_sum / self.lr_plateau_window).item())
                        plateau_loss_sum.zero_()

                if self.ema_denoise_fn_model is not None:
                    Train.ema_update_model(
                        self.ema_denoise_fn_model.parameters(),
                        self.diff_model.denoise_fn_model.parameters(),
                        rate=self.ema_rate,
                    )

                pbar.update(1)

                if self.track_pattern:
                    loss_interval_sum += loss.detach()
                    col_loss_interval_sum += col_loss
                    if self.dyn_col_weight is not None:
                        # the weights this step's loss was actually trained with
                        col_weight_interval_sum += self.dyn_col_weight.weights
                    loss_interval_count += 1

                    if (bi + 1) % self.check_interval == 0:
                        interval_loss = (loss_interval_sum / loss_interval_count).item()
                        interval_col_loss = (col_loss_interval_sum / loss_interval_count).tolist()
                        pbar.set_postfix({'loss': interval_loss})

                        loss_rec['trn_iter'].append(bi + 1)
                        loss_rec['trn_loss'].append(interval_loss)
                        for col, col_val in zip(col_names, interval_col_loss):
                            loss_rec['trn_loss_by_col'][col].append(col_val)
                        loss_rec['trn_lr'].append(step_lr)
                        if self.dyn_col_weight is not None:
                            interval_col_weight = (col_weight_interval_sum / loss_interval_count).tolist()
                            for col, weight_val in zip(col_names, interval_col_weight):
                                loss_rec['trn_col_weight'][col].append(weight_val)

                        loss_interval_sum.zero_()
                        col_loss_interval_sum.zero_()
                        col_weight_interval_sum.zero_()
                        loss_interval_count = 0

                    if (bi + 1) % self.ckpt_interval == 0:
                        self.save_checkpoint(bi + 1)

                        field_gate = self.model.denoiser.field_gate
                        if hasattr(field_gate, 'gate'):
                            self.gate_hist.append(field_gate.gate.detach().cpu())

                # feed this step's per-column loss to the column weights (refreshed at the end
                # of each window, used from the next step on); only after backward, since
                # autograd saved the weights tensor for it and an in-place update before then
                # would invalidate the graph, and after the logging above so the weights
                # recorded are the ones this step used
                if self.dyn_col_weight is not None:
                    self.dyn_col_weight.update(col_loss, col_present)

                if (bi + 1) == total_steps:
                    self.save_checkpoint(bi + 1)

        if self.track_pattern:
            attn_dir = os.path.join(self.out_dir, 'attn')
            os.makedirs(attn_dir, exist_ok=True)
            torch.save(self.gate_hist, os.path.join(attn_dir, 'field_gate_trn_hist.pt'))

            with open(os.path.join(self.out_dir, 'loss_change_rec.json'), 'w') as f:
                json.dump(loss_rec, f)
