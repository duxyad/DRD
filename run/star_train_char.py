import json
import os
import random
from copy import deepcopy

import numpy as np
import torch
import torch._inductor.config
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from lib.tabular_data_char import TabularCharDataset
from model.dynamic_col_weight import DynamicColWeight
from model.star_denoise_trans_net import StarTransNet
from model.star_diffusion_char import StarDiffusion


class Train:
    """
    Character-level counterpart of ``run.star_train.Train``: trains the
    per-cell char transformer (``StarTransNet``) with the Gaussian diffusion
    wrapper (``StarDiffusion``) on a ``TabularCharDataset``.
    """

    def __init__(
        self,
        data_path,
        tokenizer_path,
        out_dir,
        trn_step,
        check_interval,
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
        char_n_layers,
        noisy_n_layers,
        dropout,
        gumbel_temp,
        gate_init_logit,
        l1_attn_weight,
        mlm_mask_prob,
        mlm_loss_weight,
        cond_drop_prob,
        attn_impl,
        compile_mode,
        ema_rate,
        device,
        seed,
        num_workers,
        num_cols=None,
    ):
        self.data_path = data_path
        self.tokenizer_path = tokenizer_path
        self.out_dir = out_dir
        self.trn_step = trn_step
        # record the unweighted training loss averaged over every check_interval
        # steps (see do_train); <= 0 disables the recording
        self.check_interval = check_interval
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
        self.char_n_layers = char_n_layers
        self.noisy_n_layers = noisy_n_layers
        self.dropout = dropout
        self.gumbel_temp = gumbel_temp
        self.gate_init_logit = gate_init_logit
        self.l1_attn_weight = l1_attn_weight
        self.mlm_mask_prob = mlm_mask_prob
        self.mlm_loss_weight = mlm_loss_weight
        # classifier-free guidance training, see model.star_diffusion_char.StarDiffusion
        self.cond_drop_prob = cond_drop_prob
        self.attn_impl = attn_impl
        self.compile_mode = compile_mode
        self.ema_rate = ema_rate
        self.device = device
        self.seed = seed
        self.num_workers = num_workers
        # names of the numerical columns (see TabularCharDataset); None or empty: none
        self.num_cols = num_cols

        self.create_res_dir()
        self.seed_all(self.seed)
        self.dataset = self.init_dataset()
        self.dataloader = self.init_dataloader()
        self.vocab_size = len(self.dataset.char2id)
        self.model = self.init_model()
        self.diff_model = self.init_diff()
        self.ema_denoise_fn_model = self.init_ema_denoise_fn_model()
        self.optimizer = self.init_optimizer()
        self.lr_scheduler = self.init_lr_scheduler()
        self.loss_fn = self.init_loss_fn()
        self.dyn_col_weight = self.init_dyn_col_weight()
        # step of the saved checkpoint, set when training ends (only the final model is saved)
        self.ckpt_step = None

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
        # bit-identical reruns: without these, the char embedding's backward (> 3072
        # lookups per batch), the memory-efficient sdpa backward and inductor's
        # scatter-add for embedding grads all sum in a varying order. The cuBLAS
        # workspace setting only takes effect if set before the first CUDA matmul.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch._inductor.config.deterministic = True

    def init_dataset(self):
        # length makes one epoch span exactly trn_step batches regardless of row count
        return TabularCharDataset(
            csv_file=self.data_path,
            tokenizer_path=self.tokenizer_path,
            length=self.trn_step * self.batch_size,
            # rebuild the vocab from the training csv on every run, so a stale one
            # built from another file (e.g. the clean csv of an oracle run) is never
            # reused; sampling then loads this one from out_dir, matching the trained model
            rebuild_tokenizer=True,
            num_cols=self.num_cols,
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
        model = StarTransNet(
            vocab_size=self.vocab_size,
            pad_id=self.dataset.pad_id,
            col_offsets=self.dataset.col_offsets,
            d_model=self.d_model,
            n_head=self.n_head,
            char_n_layers=self.char_n_layers,
            noisy_n_layers=self.noisy_n_layers,
            dropout=self.dropout,
            gumbel_temp=self.gumbel_temp,
            gate_init_logit=self.gate_init_logit,
            mlm_mask_prob=self.mlm_mask_prob,
            attn_impl=self.attn_impl,
            cfg_enabled=self.cond_drop_prob > 0,
            num_pos=self.dataset.num_pos if self.dataset.has_num else None,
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
            num_pos=self.dataset.num_pos if self.dataset.has_num else None,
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
        return torch.optim.AdamW(self.model.parameters(), lr=self.init_lr, weight_decay=self.weight_decay)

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

    # the run's only checkpoint, the final model (and its EMA copy, if any)
    MODEL_FILE = 'char_denoising_model.pt'
    EMA_MODEL_FILE = 'char_denoising_model_ema.pt'

    def save_checkpoint(self, step):
        torch.save(self.diff_model.denoise_fn_model.state_dict(), os.path.join(self.out_dir, Train.MODEL_FILE))
        if self.ema_denoise_fn_model is not None:
            torch.save(self.ema_denoise_fn_model.state_dict(), os.path.join(self.out_dir, Train.EMA_MODEL_FILE))
        self.ckpt_step = step

    # ------------------------------------------------------------------ train
    def do_train(self):
        # loss tracking (incl. the progress-bar display) is a dev-only diagnostic,
        # on with check_interval > 0; the final checkpoint, the only one, is always saved
        track_loss = self.check_interval > 0
        if track_loss:
            loss_interval_sum = torch.zeros((), device=self.device)
            loss_interval_count = 0
            # per-check-interval loss history, dumped to out_dir at the end of training;
            # trn_loss is the total loss without the dynamic column weights (so their
            # shifts don't show up as loss changes)
            loss_rec = {
                'trn_iter': [],
                'trn_loss': [],
            }

        if self.lr_scheduler is not None:
            # kept on-device, synced once per plateau window
            plateau_loss_sum = torch.zeros((), device=self.device)

        total_steps = len(self.dataloader)
        with tqdm(total=total_steps, desc='Training') as pbar:
            for bi, batch in enumerate(self.dataloader):
                char_ids = batch['char_ids'].to(self.device, non_blocking=True)
                char_mask = batch['char_mask'].to(self.device, non_blocking=True)
                # normalized values at the numerical slots, only used with numerical columns
                num_vals = batch['num_vals'].to(self.device, non_blocking=True) if self.dataset.has_num else None

                # clean x0 the diffusion adds noise to: one-hot of the char ids
                char_onehot = F.one_hot(char_ids, num_classes=self.vocab_size).float()

                loss, plain_loss, col_loss, col_present = self.loss_fn(
                    char_onehot=char_onehot,
                    char_ids=char_ids,
                    char_mask=char_mask,
                    weighted_loss=self.weighted_loss,
                    # the same tensor every step, updated in place, so a compiled loss
                    # sees a static input and never recompiles
                    col_weights=None if self.dyn_col_weight is None else self.dyn_col_weight.weights,
                    return_col_loss=track_loss or self.dyn_col_weight is not None or self.lr_scheduler is not None,
                    num_vals=num_vals,
                )

                # L1 penalty on the shared field gate (see model.star_denoise_trans_net.FieldGate),
                # encouraging sparse field-to-field connections; .gate only exists once a forward
                # pass has run and gumbel_temp > 0 (the gate mechanism is enabled)
                total_loss = loss
                if self.l1_attn_weight > 0 and self.gumbel_temp > 0:
                    field_gate = self.model.noisy_char_encoder.encoder.field_gate
                    total_loss = total_loss + self.l1_attn_weight * field_gate.gate.sum()

                # auxiliary masked-language-model loss on the char encoder (see
                # CharTransformerEncoder.mlm_loss); populated by the forward pass
                # already run above inside self.diff_model.loss()
                if self.mlm_loss_weight > 0 and self.mlm_mask_prob > 0:
                    mlm_loss = self.model.char_encoder.mlm_loss(char_ids)
                    total_loss = total_loss + self.mlm_loss_weight * mlm_loss

                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()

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

                if track_loss:
                    loss_interval_sum += plain_loss
                    loss_interval_count += 1

                    if (bi + 1) % self.check_interval == 0:
                        interval_loss = (loss_interval_sum / loss_interval_count).item()
                        pbar.set_postfix({'loss': interval_loss})

                        loss_rec['trn_iter'].append(bi + 1)
                        loss_rec['trn_loss'].append(interval_loss)

                        loss_interval_sum.zero_()
                        loss_interval_count = 0

                # feed this step's per-column loss to the column weights (refreshed at the end
                # of each window, used from the next step on); only after backward, since
                # autograd saved the weights tensor for it and an in-place update before then
                # would invalidate the graph
                if self.dyn_col_weight is not None:
                    self.dyn_col_weight.update(col_loss, col_present)

                if (bi + 1) == total_steps:
                    self.save_checkpoint(bi + 1)

        if track_loss:
            with open(os.path.join(self.out_dir, 'loss_change_rec.json'), 'w') as f:
                json.dump(loss_rec, f)
