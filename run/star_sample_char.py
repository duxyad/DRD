import os
import random

import numpy as np
import torch
import torch._inductor.config
from torch.utils.data import DataLoader
from tqdm import tqdm

from lib.tabular_data_char import TabularCharDataset
from model.star_denoise_trans_net import StarTransNet
from model.star_diffusion_char import StarDiffusion


def pad_batch(x, size):
    """Pad ``x`` along dim 0 to ``size`` rows with copies of its last row."""
    if len(x) == size:
        return x
    return torch.cat([x, x[-1:].expand(size - len(x), *x.shape[1:])])


class Sample:
    """
    Character-level counterpart of ``run.star_sample.Sample``: loads a trained
    ``StarTransNet`` / ``StarDiffusion`` pair (see ``run.star_train_char``) and
    runs the reverse diffusion over a ``TabularCharDataset`` built from the
    dirty csv ``n_samples`` times, then hands the argmaxed predictions to
    ``TabularCharDataset.decode``, which snaps each sample of each cell to its
    closest column domain value and majority-votes them to build the repaired csv (see that method for what decoding covers).
    A vote is accepted only where at least vote_threshold samples agree on it.
    """

    def __init__(
        self,
        dirty_csv,
        repaired_csv,
        tokenizer_path,
        out_dir,
        batch_size,
        objective,
        scheduler,
        time_step,
        sampling_steps,
        guidance_scale,
        n_samples,
        vote_threshold,
        d_model,
        n_head,
        char_n_layers,
        noisy_n_layers,
        dropout,
        gumbel_temp,
        mlm_mask_prob,
        cond_drop_prob,
        attn_impl,
        compile_mode,
        is_ema_model,
        device,
        seed,
        num_workers,
        num_cols=None,
    ):
        self.dirty_csv = dirty_csv
        self.repaired_csv = repaired_csv
        self.tokenizer_path = tokenizer_path
        self.out_dir = out_dir
        self.batch_size = batch_size
        self.objective = objective
        self.scheduler = scheduler
        self.time_step = time_step
        self.sampling_steps = sampling_steps
        self.guidance_scale = guidance_scale
        assert n_samples >= 1, f'n_samples must be >= 1, got {n_samples}'
        self.n_samples = n_samples
        assert 1 <= vote_threshold <= n_samples, f'vote_threshold must be in 1..n_samples ({n_samples}), got {vote_threshold}'
        self.vote_threshold = vote_threshold
        self.d_model = d_model
        self.n_head = n_head
        self.char_n_layers = char_n_layers
        self.noisy_n_layers = noisy_n_layers
        self.dropout = dropout
        self.gumbel_temp = gumbel_temp
        self.mlm_mask_prob = mlm_mask_prob
        # training-side setting, only needed to rebuild the model with its null condition
        self.cond_drop_prob = cond_drop_prob
        self.attn_impl = attn_impl
        self.compile_mode = compile_mode
        self.is_ema_model = is_ema_model
        self.device = device
        self.seed = seed
        self.num_workers = num_workers
        # names of the numerical columns (see TabularCharDataset); None or empty: none
        self.num_cols = num_cols

        self.seed_all(self.seed)
        self.dataset = self.init_dataset()
        self.dataloader = self.init_dataloader()
        self.vocab_size = len(self.dataset.char2id)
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
        # bit-identical reruns: without these, the char embedding's backward (> 3072
        # lookups per batch), the memory-efficient sdpa backward and inductor's
        # scatter-add for embedding grads all sum in a varying order. The cuBLAS
        # workspace setting only takes effect if set before the first CUDA matmul.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch._inductor.config.deterministic = True

    def init_dataset(self):
        # no length override: one pass over the real rows of the dirty csv
        return TabularCharDataset(csv_file=self.dirty_csv, tokenizer_path=self.tokenizer_path, num_cols=self.num_cols)

    def init_dataloader(self):
        return DataLoader(
            self.dataset,
            num_workers=self.num_workers,
            pin_memory=True,
            batch_size=self.batch_size,
            shuffle=False,
        )

    def init_model(self):
        model_name = 'char_denoising_model_ema.pt' if self.is_ema_model else 'char_denoising_model.pt'
        model_path = os.path.join(self.out_dir, model_name)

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
            mlm_mask_prob=self.mlm_mask_prob,
            attn_impl=self.attn_impl,
            cfg_enabled=self.cond_drop_prob > 0,
            num_pos=self.dataset.num_pos if self.dataset.has_num else None,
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
            guidance_scale=self.guidance_scale,
            num_pos=self.dataset.num_pos if self.dataset.has_num else None,
        )

    # ------------------------------------------------------------------ sample
    @torch.no_grad()
    def do_sample(self):
        self.model.eval()

        # argmaxed ids, one (bs, sample_len) per sample, for decoding
        samples_ls = []
        # predicted normalized values at the numerical slots, one (bs, n_num) per sample
        has_num = self.dataset.has_num
        num_pos = torch.tensor(self.dataset.num_pos, dtype=torch.bool, device=self.device)
        num_ls = []
        with tqdm(total=len(self.dataset), desc='Sampling') as pbar:
            for batch in self.dataloader:
                # the last batch is padded up to batch_size (and the padding dropped from the
                # samples), so every call has the same batch shape and the compiled model
                # neither recompiles nor records new CUDA graphs for it (rows are sampled
                # independently, so the padding rows only shift the RNG stream)
                n_rows = len(batch['char_ids'])
                char_ids = pad_batch(batch['char_ids'], self.batch_size).to(self.device, non_blocking=True)
                char_mask = pad_batch(batch['char_mask'], self.batch_size).to(self.device, non_blocking=True)
                num_vals = (
                    pad_batch(batch['num_vals'], self.batch_size).to(self.device, non_blocking=True) if has_num else None
                )

                # same batch shape every call, so reduce-overhead's CUDA graphs are reused;
                # the RNG moves on between calls, so the samples differ
                batch_ids = []
                batch_num = []
                for _ in range(self.n_samples):
                    sample = self.diff_model.sample(char_ids, char_mask, num_vals)
                    sample = sample[:n_rows]
                    batch_ids.append(sample.argmax(dim=-1).cpu())
                    if has_num:
                        batch_num.append(sample[:, num_pos, 0].cpu())

                samples_ls.append(torch.stack(batch_ids))
                if has_num:
                    num_ls.append(torch.stack(batch_num))
                pbar.update(n_rows)

        # (n_samples, n_rows, sample_len)
        all_ids = torch.cat(samples_ls, dim=1)
        # (n_samples, n_rows, n_num)
        all_num = torch.cat(num_ls, dim=1).numpy() if has_num else None
        repaired_df = self.dataset.decode(all_ids, vote_threshold=self.vote_threshold, pred_num=all_num)

        os.makedirs(os.path.dirname(os.path.abspath(self.repaired_csv)), exist_ok=True)
        repaired_df.to_csv(self.repaired_csv, index=False)
        return repaired_df
