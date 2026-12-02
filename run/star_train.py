import json
import os
import random
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lib.tabular_data import TabularDataset
from model.star_denoise_net import StarDiffusionNet
from model.star_denoise_net_shared import SharedStarDiffusionNet
from model.star_diffusion_field import StarDiffusion


class Train:
    def __init__(
        self,
        data_path,
        is_mix_data,
        out_dir,
        trn_step,
        check_interval,
        lr,
        weight_decay,
        is_anneal_lr,
        batch_size,
        num_enc_mode,
        cat_enc_mode,
        cat_model,
        data_expansion,
        use_constraints,
        sample_mode,
        objective,
        weighted_loss,
        mask_nan_input,
        model_type,
        cond_mode,
        d_model,
        n_layers,
        is_res,
        n_head,
        init_weights,
        n_attn_layers,
        dropout,
        time_step,
        scheduler,
        device,
        seed,
        num_workers,
        l1_attn_weight=0.0,
        track_pattern=False,
        gumbel_temp=1.0,
    ):
        self.data_path = data_path
        self.is_mix_data = is_mix_data
        self.out_dir = out_dir
        self.trn_step = trn_step
        self.check_interval = check_interval
        self.init_lr = lr
        self.weight_decay = weight_decay
        self.is_anneal_lr = is_anneal_lr
        self.batch_size = batch_size
        self.num_enc_mode = num_enc_mode
        self.cat_enc_mode = cat_enc_mode
        self.cat_model = cat_model
        self.data_expansion = data_expansion
        self.use_constraints = use_constraints
        self.sample_mode = sample_mode
        self.objective = objective
        self.weighted_loss = weighted_loss
        self.mask_nan_input = mask_nan_input
        self.model_type = model_type
        self.cond_mode = cond_mode
        self.d_model = d_model
        self.n_layers = n_layers
        self.is_res = is_res
        self.n_head = n_head
        self.init_weights = init_weights
        self.n_attn_layers = n_attn_layers
        self.dropout = dropout
        self.time_step = time_step
        self.scheduler = scheduler
        self.device = device
        self.seed = seed
        self.num_workers = num_workers
        self.l1_attn_weight = l1_attn_weight
        self.track_pattern = track_pattern
        self.gumbel_temp = gumbel_temp

        self.create_res_dir()
        self.seed_all(self.seed)
        self.dataset = self.init_dataset()
        self.dataloader = self.init_dataloader()
        self.model = self.init_model()
        self.diff_model = self.init_diff()
        self.ema_denosing_fn_model = self.init_ema_denoise_fn_model()
        self.optimizer = self.init_optimizer()

        self.global_logits_matrix_ls = [[] for _ in range(self.n_attn_layers)]
        self.gate_attn_matrix_ls = [[] for _ in range(self.n_attn_layers)]

    def init_optimizer(self):
        # If anneal_lr is used, the actual learning rate will
        # be changed during the process
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.init_lr, weight_decay=self.weight_decay)
        # optimizer = torch.optim.Adam(self.model.parameters(), lr=self.init_lr)
        return optimizer

    def anneal_lr(self, step):
        frac_done = step / self.trn_step
        lr = self.init_lr * (1 - frac_done)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    @staticmethod
    # todo: rate is also a paramter worth tuning
    def ema_update_model(target_params, source_params, rate=0.8):
        for targ, src in zip(target_params, source_params):
            targ.detach().mul_(rate).add_(src.detach(), alpha=1 - rate)

    def init_ema_denoise_fn_model(self):
        ema_denosing_fn_model = deepcopy(self.diff_model.denoise_fn_model)
        for param in ema_denosing_fn_model.parameters():
            param.detach_()
        return ema_denosing_fn_model

    def init_model(self):
        if self.model_type == 'star':
            common_kwargs = dict(
                cols_nunique_ls=self.dataset.cols_nunique_ls,
                dim_data_ls=self.dataset.transformer.dim_data_ls,
                cat_cols_index=self.dataset.transformer.cat_cols_index,
                num_cols_index=self.dataset.transformer.num_cols_index,
                ext_cols_index=self.dataset.transformer.ext_cols_index,
                d_model=self.d_model,
                n_head=self.n_head,
                f_net_num_layers=self.n_layers,
                is_res=self.is_res,
                dropout_p=self.dropout,
                init_weights=self.init_weights,
                track_pattern=self.track_pattern,
                n_attn_layers=self.n_attn_layers,
                gumbel_temp=self.gumbel_temp,
            )
            if self.cond_mode.startswith('shared_'):
                actual_cond_mode = self.cond_mode[len('shared_') :]
                field_emb_with_time = actual_cond_mode.endswith('_ft')
                if field_emb_with_time:
                    actual_cond_mode = actual_cond_mode[: -len('_ft')]
                model = SharedStarDiffusionNet(
                    cond_mode=actual_cond_mode,
                    field_emb_with_time=field_emb_with_time,
                    **common_kwargs,
                )
            else:
                model = StarDiffusionNet(
                    cond_mode=self.cond_mode,
                    **common_kwargs,
                )
        else:
            raise NotImplementedError
        model = model.to(self.device)
        return model

    def init_diff(self):
        diffusion = StarDiffusion(
            denoise_fn_model=self.model,
            time_steps=self.time_step,
            scheduler=self.scheduler,
            objective=self.objective,
        )
        return diffusion

    def init_dataset(self):
        return TabularDataset(
            csv_file=self.data_path,
            mix_data=self.is_mix_data,
            save_dir=self.out_dir,
            num_enc_mode=self.num_enc_mode,
            cat_enc_mode=self.cat_enc_mode,
            length=self.trn_step * self.batch_size,
            sample_mode=self.sample_mode,
            data_expansion=self.data_expansion,
            use_constraints=self.use_constraints,
        )

    def init_dataloader(self):
        return DataLoader(
            self.dataset, num_workers=self.num_workers, pin_memory=True, batch_size=self.batch_size, shuffle=True
        )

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

    def save_model(self):
        model_name = 'raw_model.pt' if not self.is_mix_data else 'mix_model.pt'
        ema_model_name = 'raw_model_ema.pt' if not self.is_mix_data else 'mix_model_ema.pt'
        torch.save(self.diff_model.denoise_fn_model.state_dict(), os.path.join(self.out_dir, model_name))
        torch.save(self.ema_denosing_fn_model.state_dict(), os.path.join(self.out_dir, ema_model_name))

    def do_train(self):
        loss_rec = {'trn_loss_num': [], 'trn_loss_cat': [], 'trn_iter': []}
        num_loss_interval_ls = []
        cat_loss_interval_ls = []

        total_steps = len(self.dataloader)
        with tqdm(total=total_steps, desc='Training') as pbar:
            for bi, batch in enumerate(self.dataloader):
                orig_values = batch['orig_values']
                orig_mask = batch['orig_mask']
                encoded_values = batch['encoded_values']
                encoded_mask = batch['encoded_mask']

                orig_values = orig_values.to(self.device)
                orig_mask = orig_mask.to(self.device)
                encoded_values = encoded_values.to(self.device)
                encoded_mask = encoded_mask.to(self.device)

                num_cols_index = self.dataset.transformer.num_cols_index
                cat_cols_index = self.dataset.transformer.cat_cols_index
                dim_ls = self.dataset.transformer.dim_data_ls

                ################################################
                # ratio = 1
                # if bi < ratio * total_steps:
                #     eps = (self.entmax_alpha - 1) * (bi / (ratio * total_steps))
                #     tp_entmax = 1 + (
                #         eps if eps > 0.000001 else 0.000001)
                # else:
                #     tp_entmax = self.entmax_alpha
                # self.diff_model.denoise_fn_model.att_block.entmax_alpha = tp_entmax

                res_dict = self.diff_model.loss(
                    x=encoded_values,
                    num_cols_index=num_cols_index,
                    cat_cols_index=cat_cols_index,
                    cat_model=self.cat_model,
                    dim_ls=dim_ls,
                    cond=orig_values,
                    x_mask=encoded_mask,
                    cond_mask=orig_mask,
                    mask_nan_input=self.mask_nan_input,
                    weighted_loss=self.weighted_loss,
                )

                # Depending on the types of columns the data contains (and on cat_model),
                # there may or may not be a num/cat mean loss; a missing one contributes 0.
                num_mean_loss = res_dict.get('num_mean_loss', 0.0)
                cat_mean_loss = res_dict.get('cat_mean_loss', 0.0)
                avg_loss = num_mean_loss + cat_mean_loss

                num_loss_interval_ls.append(
                    num_mean_loss.item() if torch.is_tensor(num_mean_loss) else num_mean_loss
                )
                cat_loss_interval_ls.append(
                    cat_mean_loss.item() if torch.is_tensor(cat_mean_loss) else cat_mean_loss
                )

                if self.l1_attn_weight > 0:
                    # half_steps = total_steps // 2
                    # if bi > half_steps:
                    #     effective_l1_weight = self.l1_attn_weight * (bi - half_steps) / (total_steps - half_steps)
                    #     for attn_block in self.diff_model.denoise_fn_model.attn_blocks:
                    #         avg_loss = avg_loss + effective_l1_weight * attn_block.gate.sum()
                    for attn_block in self.diff_model.denoise_fn_model.attn_blocks:
                        avg_loss = avg_loss + self.l1_attn_weight * attn_block.gate.sum()

                self.optimizer.zero_grad()
                avg_loss.backward()
                self.optimizer.step()

                if self.is_anneal_lr:
                    self.anneal_lr(bi)

                Train.ema_update_model(
                    self.ema_denosing_fn_model.parameters(), self.diff_model.denoise_fn_model.parameters()
                )

                pbar.update(1)

                if (bi + 1) % self.check_interval == 0:
                    # the average of the per-batch mean losses over the checking interval
                    num_interval_loss = sum(num_loss_interval_ls) / len(num_loss_interval_ls)
                    cat_interval_loss = sum(cat_loss_interval_ls) / len(cat_loss_interval_ls)

                    # update the description of the progress bar
                    pbar.set_postfix({'num loss': num_interval_loss, 'cat loss': cat_interval_loss})

                    # update some vars that's been traced for dev
                    if self.track_pattern:
                        for i_layer in range(self.n_attn_layers):
                            self.global_logits_matrix_ls[i_layer].append(
                                self.model.attn_blocks[i_layer].gate_logits_masked.detach().cpu()
                            )

                            if hasattr(self.model.attn_blocks[i_layer], 'gate'):
                                self.gate_attn_matrix_ls[i_layer].append(
                                    self.model.attn_blocks[i_layer].gate.detach().cpu()
                                )

                        loss_rec['trn_loss_num'].append(num_interval_loss)
                        loss_rec['trn_loss_cat'].append(cat_interval_loss)
                        loss_rec['trn_iter'].append(bi)

                    # reset these vars for the next period recording
                    num_loss_interval_ls = []
                    cat_loss_interval_ls = []

        self.save_model()

        if self.track_pattern:
            os.makedirs(os.path.join(self.out_dir, 'attn'), exist_ok=True)
            torch.save(self.global_logits_matrix_ls, os.path.join(self.out_dir, 'attn', 'global_logits_trn_hist.pt'))

            torch.save(self.gate_attn_matrix_ls, os.path.join(self.out_dir, 'attn', 'global_attn_trn_hist.pt'))

            with open(os.path.join(self.out_dir, 'loss_change_rec.json'), 'w') as f:
                json.dump(loss_rec, f)
