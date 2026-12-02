import os
import pickle
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lib.tabular_data import TabularDataset
from model.star_denoise_net import StarDiffusionNet
from model.star_denoise_net_shared import SharedStarDiffusionNet
from model.star_diffusion_field import StarDiffusion


class Sample:
    def __init__(
        self,
        dirty_csv,
        repaired_csv,
        is_mix_data,
        out_dir,
        batch_size,
        num_enc_mode,
        cat_enc_mode,
        cat_model,
        data_expansion,
        use_constraints,
        sample_mode,
        objective,
        mask_nan_input,
        model_type,
        cond_mode,
        d_model,
        n_layers,
        is_res,
        n_head,
        n_attn_layers,
        is_ema_model,
        time_step,
        sampling_steps,
        scheduler,
        sample_times,
        device,
        seed,
        num_workers,
        track_pattern=False,
        clean_csv=None,
        gumbel_temp=1.0,
    ):
        self.dirty_csv = dirty_csv
        self.repaired_csv = repaired_csv
        self.is_mix_data = is_mix_data
        self.out_dir = out_dir
        self.batch_size = batch_size
        self.num_enc_mode = num_enc_mode
        self.cat_enc_mode = cat_enc_mode
        self.cat_model = cat_model
        self.data_expansion = data_expansion
        self.use_constraints = use_constraints
        self.sample_mode = sample_mode
        self.objective = objective
        self.mask_nan_input = mask_nan_input
        self.model_type = model_type
        self.cond_mode = cond_mode
        self.d_model = d_model
        self.n_layers = n_layers
        self.is_res = is_res
        self.n_head = n_head
        self.n_attn_layers = n_attn_layers
        self.is_ema_model = is_ema_model
        self.time_step = time_step
        self.sampling_steps = sampling_steps
        self.scheduler = scheduler
        self.sample_times = sample_times
        self.device = device
        self.seed = seed
        self.num_workers = num_workers

        self.track_pattern = track_pattern
        self.clean_csv = clean_csv
        self.gumbel_temp = gumbel_temp

        self.seed_all(self.seed)
        self.dataset = self.init_dataset()
        self.dataloader = self.init_dataloader()
        self.model = self.init_model()
        self.diff_model = self.init_diff()

    def init_model(self):
        if self.is_mix_data:
            model_name = 'mix_model.pt' if not self.is_ema_model else 'mix_model_ema.pt'
        else:
            model_name = 'raw_model.pt' if not self.is_ema_model else 'raw_model_ema.pt'
        model_path = os.path.join(self.out_dir, model_name)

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

        model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
        model = model.to(self.device)
        return model

    def init_diff(self):
        diffusion = StarDiffusion(
            denoise_fn_model=self.model,
            time_steps=self.time_step,
            scheduler=self.scheduler,
            objective=self.objective,
            sampling_steps=self.sampling_steps,
        )
        return diffusion

    def init_dataset(self):
        return TabularDataset(
            csv_file=self.dirty_csv,
            mix_data=self.is_mix_data,
            save_dir=self.out_dir,
            num_enc_mode=self.num_enc_mode,
            cat_enc_mode=self.cat_enc_mode,
            sample_mode=self.sample_mode,
            data_expansion=self.data_expansion,
            use_constraints=self.use_constraints,
        )

    def init_dataloader(self):
        return DataLoader(
            self.dataset, num_workers=self.num_workers, pin_memory=True, batch_size=self.batch_size, shuffle=False
        )

    def seed_all(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['PYTHONHASHSEED'] = str(seed)

    def do_sample(self):
        self.model.eval()

        sample_dfs = []
        sample_size = sum(self.dataset.transformer.dim_data_ls)
        cat_cols_index = self.dataset.transformer.cat_cols_index
        num_cols_index = self.dataset.transformer.num_cols_index
        n_samples = len(self.dataset)

        # Multiple independent sampling runs
        for st in range(self.sample_times):
            all_samples_ls = []
            with tqdm(total=n_samples, desc=f'Sampling {st + 1}/{self.sample_times}') as pbar:
                for batch in self.dataloader:
                    orig_values = batch['orig_values'].to(self.device)
                    orig_mask = batch['orig_mask'].to(self.device)

                    sample = self.diff_model.sample(
                        sample_size=sample_size,
                        cond=orig_values,
                        num_cols_index=num_cols_index,
                        cat_cols_index=cat_cols_index,
                        cat_model=self.cat_model,
                        dim_ls=self.dataset.transformer.dim_data_ls,
                        cond_mask=orig_mask,
                        mask_nan_input=self.mask_nan_input,
                    )
                    all_samples_ls.append(sample)
                    pbar.update(len(orig_values))

            all_samples = torch.cat(all_samples_ls, dim=0).cpu()

            # Convert model output (all modeled columns) to labels, then to domain space
            labels_df, cols_wise_orig_tensor_dic = self.dataset.inverse_output2label(all_samples)

            # Save tracking tensors if needed (existing logic)
            if self.track_pattern:
                tensor_dir = os.path.join(self.out_dir, 'orig_res_tensor')
                os.makedirs(tensor_dir, exist_ok=True)
                filepath = os.path.join(tensor_dir, f'repaired_tensor_{st}.pt')
                torch.save(cols_wise_orig_tensor_dic, filepath)

            sample_dfs.append(self.dataset.inverse_label2domain(labels_df))

        # Aggregate multiple sample_times runs (existing logic)
        if len(sample_dfs) > 1:
            concatenated_df = pd.concat(sample_dfs, keys=range(len(sample_dfs)))
            final_df = concatenated_df.groupby(level=1).apply(lambda x: x.mode().iloc[0])
        else:
            final_df = sample_dfs[0]

        final_df.to_csv(self.repaired_csv, index=False)

        # for experiment analysis
        if self.track_pattern:
            attn_dir = os.path.join(self.out_dir, 'attn')
            os.makedirs(attn_dir, exist_ok=True)

            for li in range(self.n_attn_layers):
                torch.save(
                    self.model.attn_blocks[li].gate_logits_masked.detach().cpu(),
                    os.path.join(attn_dir, f'global_logits_layer{li}.pt'),
                )

            # Keep index maps
            with open(os.path.join(self.out_dir, 'index2name.pkl'), 'wb') as f:
                pickle.dump(self.dataset.transformer.index2name, f)
            with open(os.path.join(self.out_dir, 'name2index.pkl'), 'wb') as f:
                pickle.dump(self.dataset.transformer.name2index, f)
