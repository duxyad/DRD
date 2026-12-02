import os
import random

import numpy as np
import torch
import torch._inductor.config
from torch.utils.data import DataLoader
from tqdm import tqdm

from lib.tabular_data_cell import TabularCellDataset
from model.star_denoise_cell_net import StarCellNet
from model.star_diffusion_cell import StarDiffusion


def pad_batch(x, size):
    """Pad ``x`` along dim 0 to ``size`` rows with copies of its last row."""
    if len(x) == size:
        return x
    return torch.cat([x, x[-1:].expand(size - len(x), *x.shape[1:])])


class Sample:
    """
    Cell-level sampler: loads a trained ``StarCellNet`` / ``StarDiffusion`` pair
    (see ``run.star_train_cell``) and runs the reverse diffusion over a
    ``TabularCellDataset`` built from the dirty csv ``n_samples`` times, then
    argmaxes each cell within its column (``TabularCellDataset.argmax_cells``)
    and hands the ids to ``TabularCellDataset.decode``, which majority-votes
    each cell over the samples to build the repaired csv.
    """

    def __init__(
        self,
        dirty_csv,
        repaired_csv,
        value_vocab_path,
        out_dir,
        batch_size,
        objective,
        scheduler,
        time_step,
        sampling_steps,
        corrupt_steps,
        guidance_scale,
        n_samples,
        d_model,
        n_head,
        noisy_n_layers,
        dropout,
        gumbel_temp,
        cond_drop_prob,
        attn_impl,
        compile_mode,
        compute_dtype,
        is_ema_model,
        ckpt_step,
        save_x0,
        device,
        seed,
        num_workers,
    ):
        self.dirty_csv = dirty_csv
        self.repaired_csv = repaired_csv
        self.value_vocab_path = value_vocab_path
        self.out_dir = out_dir
        self.batch_size = batch_size
        self.objective = objective
        self.scheduler = scheduler
        self.time_step = time_step
        self.sampling_steps = sampling_steps
        self.corrupt_steps = corrupt_steps
        self.guidance_scale = guidance_scale
        assert n_samples >= 1, f'n_samples must be >= 1, got {n_samples}'
        self.n_samples = n_samples
        self.d_model = d_model
        self.n_head = n_head
        self.noisy_n_layers = noisy_n_layers
        self.dropout = dropout
        self.gumbel_temp = gumbel_temp
        # training-side setting, only needed to rebuild the model with its null condition
        self.cond_drop_prob = cond_drop_prob
        self.attn_impl = attn_impl
        self.compile_mode = compile_mode
        assert compute_dtype in ('fp32', 'bf16'), f'unknown compute_dtype {compute_dtype!r}'
        self.compute_dtype = compute_dtype
        self.is_ema_model = is_ema_model
        self.ckpt_step = ckpt_step
        self.save_x0 = save_x0
        self.device = device
        self.seed = seed
        self.num_workers = num_workers

        self.seed_all(self.seed)
        self.dataset = self.init_dataset()
        self.dataloader = self.init_dataloader()
        self.model = self.init_model()
        self.diff_model = self.init_diff()
        if self.compile_mode != 'none':
            # the reverse-diffusion loop calls the model once per timestep; each output is
            # consumed before the next call, which is what reduce-overhead's CUDA graphs need
            self.diff_model.denoise_fn_model = torch.compile(
                self.model, mode=None if self.compile_mode == 'default' else self.compile_mode
            )

    # ------------------------------------------------------------------ setup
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
        # no length override: one pass over the real rows of the dirty csv
        return TabularCellDataset(csv_file=self.dirty_csv, value_vocab_path=self.value_vocab_path)

    def init_dataloader(self):
        return DataLoader(
            self.dataset,
            num_workers=self.num_workers,
            pin_memory=True,
            batch_size=self.batch_size,
            shuffle=False,
        )

    def init_model(self):
        base_name = 'cell_model_ema' if self.is_ema_model else 'cell_model'
        model_name = f'{base_name}_step{self.ckpt_step}.pt'
        model_path = os.path.join(self.out_dir, model_name)

        model = StarCellNet(
            col_offsets=self.dataset.col_offsets,
            d_model=self.d_model,
            n_head=self.n_head,
            noisy_n_layers=self.noisy_n_layers,
            dropout=self.dropout,
            gumbel_temp=self.gumbel_temp,
            attn_impl=self.attn_impl,
            cfg_enabled=self.cond_drop_prob > 0,
        )
        model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
        return model.to(self.device)

    def init_diff(self):
        return StarDiffusion(
            denoise_fn_model=self.model,
            time_steps=self.time_step,
            scheduler=self.scheduler,
            objective=self.objective,
            col_offsets=self.dataset.col_offsets,
            sampling_steps=self.sampling_steps,
            corrupt_steps=self.corrupt_steps,
            guidance_scale=self.guidance_scale,
        )

    # ------------------------------------------------------------------ sample
    @torch.no_grad()
    def do_sample(self):
        self.model.eval()

        # per-column argmaxed local value ids, one (bs, n_cols) per sample, for decoding
        samples_ls = []
        if self.save_x0:
            # raw predicted x0, written as one (bs, onehot_dim) shard per batch and sample
            # right away, so it can be inspected without rerunning the sampling
            x0_dir = os.path.join(self.out_dir, 'x0')
            os.makedirs(x0_dir, exist_ok=True)
        with tqdm(total=len(self.dataset), desc='Sampling') as pbar:
            for bi, batch in enumerate(self.dataloader):
                # the last batch is padded up to batch_size (and the padding dropped from the
                # samples), so every call has the same batch shape and the compiled model
                # neither recompiles nor records new CUDA graphs for it (rows are sampled
                # independently, so the padding rows only shift the RNG stream)
                n_rows = len(batch['value_ids'])
                value_ids = pad_batch(batch['value_ids'], self.batch_size).to(self.device, non_blocking=True)
                cell_mask = pad_batch(batch['cell_mask'], self.batch_size).to(self.device, non_blocking=True)

                # same batch shape every call, so reduce-overhead's CUDA graphs are reused;
                # the RNG moves on between calls, so the samples differ
                batch_ids = []
                for si in range(self.n_samples):
                    with torch.autocast(
                        torch.device(self.device).type, dtype=torch.bfloat16, enabled=self.compute_dtype == 'bf16'
                    ):
                        sample = self.diff_model.sample(value_ids, cell_mask)
                    sample = sample[:n_rows]
                    batch_ids.append(self.dataset.argmax_cells(sample).cpu())
                    if self.save_x0:
                        # batches are in dataset order, so concatenating a sample's shards by
                        # batch index gives its (n_rows, onehot_dim) x0
                        torch.save(
                            sample.cpu(),
                            os.path.join(x0_dir, f'x0_step{self.ckpt_step}_sample{si}_batch{bi:05d}.pt'),
                        )

                samples_ls.append(torch.stack(batch_ids))
                pbar.update(n_rows)

        # (n_samples, n_rows, n_cols)
        all_ids = torch.cat(samples_ls, dim=1)
        repaired_df = self.dataset.decode(all_ids)

        os.makedirs(os.path.dirname(os.path.abspath(self.repaired_csv)), exist_ok=True)
        repaired_df.to_csv(self.repaired_csv, index=False)
        return repaired_df
