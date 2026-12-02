"""
Interchangeable implementations of the attention core (scores -> masked softmax
-> weighted sum of values) shared by the self- and cross-attention modules in
model.star_denoise_trans_net. All of them take the same inputs and agree up to
float rounding, so the choice only affects speed and memory:

- 'manual': hand-written matmul/softmax; slowest, but every intermediate (e.g.
            the attention weights) is a plain tensor, which makes it the
            reference implementation and the easiest one to debug
- 'sdpa':   F.scaled_dot_product_attention with an additive float mask
- 'flex':   FlexAttention; the static layout mask becomes a block mask so fully
            excluded blocks are skipped, padding and the log-prior are applied
            per score; always compiled (it is very slow eagerly), no attention
            dropout
"""

import math

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

# block mask granularity and the kernel's query / key tile sizes; the block size must
# be a multiple of both tiles. Pinning the tiles matters for short rows: below 128
# queries flex switches to its decoding kernel, whose default query tile is the whole
# row rounded up to a power of two (e.g. 128 for 75 chars), which a 64 block is not
# a multiple of
FLEX_BLOCK_SIZE = 32
FLEX_KERNEL_OPTIONS = {'BLOCK_M': 32, 'BLOCK_N': 32}

# compiled once at import; when the whole step is torch.compile'd as well, this
# wrapper is simply traced into the outer graph
_compiled_flex_attention = torch.compile(flex_attention)


class StaticMask:
    """
    A batch-independent (len_q, len_k) attention layout, kept in the forms each
    implementation needs: `blocked` (bool, True marks a query/key pair to
    exclude) for manual/sdpa, and a FlexAttention BlockMask for flex (only built
    when asked for, as it costs a little to create).
    """

    def __init__(self, allowed, with_block_mask=False):
        # allowed: (len_q, len_k) bool, True where the query may attend to the key
        self.blocked = ~allowed
        self.block_mask = None
        if with_block_mask:
            len_q, len_k = allowed.shape
            self.block_mask = create_block_mask(
                lambda b, h, qi, ki: allowed[qi, ki],
                None,
                None,
                len_q,
                len_k,
                device=allowed.device,
                BLOCK_SIZE=FLEX_BLOCK_SIZE,
            )


def manual_attention(q, k, v, mask=None, key_padding_mask=None, log_prior=None, dropout_p=0.0):
    # q: (bs, n_head, len_q, d_k); k, v: (bs, n_head, len_k, d_k)
    # mask: StaticMask or None; key_padding_mask: (bs, len_k) bool, True = exclude
    # log_prior: (len_q, len_k) additive bias, shared across batch and heads
    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])

    if mask is not None:
        logits = logits.masked_fill(mask.blocked[None, None, :, :], float('-inf'))
    if key_padding_mask is not None:
        logits = logits.masked_fill(key_padding_mask[:, None, None, :], float('-inf'))
    if log_prior is not None:
        logits = logits + log_prior[None, None, :, :]  # broadcast over batch and heads

    # a query with no valid key left (e.g. a fully-padded cell, or every other field
    # in the row is NaN) would leave a row of all -inf and turn softmax into NaN;
    # zero such rows instead so they carry no information forward
    all_masked_rows = (logits == float('-inf')).all(dim=-1, keepdim=True)
    logits = torch.where(all_masked_rows, torch.zeros_like(logits), logits)
    attn = torch.softmax(logits, dim=-1)
    attn = torch.where(all_masked_rows, torch.zeros_like(attn), attn)
    attn = F.dropout(attn, p=dropout_p)

    return torch.matmul(attn, v)


def sdpa_attention(q, k, v, mask=None, key_padding_mask=None, log_prior=None, dropout_p=0.0):
    if mask is None and key_padding_mask is None and log_prior is None:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)

    # (bs | 1, 1, len_q, len_k), broadcast over heads (and batch when no padding mask)
    blocked = torch.zeros(1, 1, q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device)
    if mask is not None:
        blocked = blocked | mask.blocked[None, None, :, :]
    if key_padding_mask is not None:
        blocked = blocked | key_padding_mask[:, None, None, :]
    if log_prior is not None:
        blocked = blocked | torch.isinf(log_prior)[None, None, :, :]

    bias = torch.zeros(blocked.shape, dtype=q.dtype, device=q.device).masked_fill(blocked, float('-inf'))
    if log_prior is not None:
        bias = bias + log_prior[None, None, :, :].to(q.dtype)

    # a query with no valid key left would leave a row of all -inf and turn
    # softmax into NaN; unmask such rows for the kernel and zero their output
    # so they carry no information forward
    all_masked_rows = blocked.all(dim=-1, keepdim=True)
    bias = bias.masked_fill(all_masked_rows, 0.0)

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dropout_p)
    return out.masked_fill(all_masked_rows, 0.0)


def flex_attention_impl(q, k, v, mask=None, key_padding_mask=None, log_prior=None, dropout_p=0.0):
    assert dropout_p == 0.0, 'flex attention does not support attention dropout'
    # fully-masked query rows come out as 0 (with finite grads) natively, so no
    # special handling is needed here
    if key_padding_mask is None and log_prior is None:
        score_mod = None
    elif log_prior is None:

        def score_mod(score, b, h, qi, ki):
            return torch.where(key_padding_mask[b, ki], float('-inf'), score)

    elif key_padding_mask is None:

        def score_mod(score, b, h, qi, ki):
            return score + log_prior[qi, ki]

    else:

        def score_mod(score, b, h, qi, ki):
            return torch.where(key_padding_mask[b, ki], float('-inf'), score + log_prior[qi, ki])

    block_mask = None
    if mask is not None:
        assert mask.block_mask is not None, 'flex attention needs a StaticMask built with with_block_mask=True'
        block_mask = mask.block_mask
    return _compiled_flex_attention(
        q, k, v, score_mod=score_mod, block_mask=block_mask, kernel_options=FLEX_KERNEL_OPTIONS
    )


def no_key_queries(mask, key_padding_mask=None, log_prior=None):
    # mask: StaticMask; key_padding_mask: (bs, len_k) bool, True = exclude, or None
    # log_prior: (len_q, len_k) additive bias with -inf for a blocked pair, or None
    # returns (bs | 1, len_q) bool, True for a query that the same arguments given to an
    # attention call leave with no valid key, i.e. whose output the implementations zero
    allowed = ~mask.blocked
    if log_prior is not None:
        allowed = allowed & ~torch.isinf(log_prior)
    if key_padding_mask is None:
        return ~allowed.any(dim=-1)[None]
    # count each query's valid keys with one matmul instead of a (bs, len_q, len_k) grid
    n_keys = (~key_padding_mask).float() @ allowed.T.float()
    return n_keys == 0


ATTN_IMPLS = {
    'manual': manual_attention,
    'sdpa': sdpa_attention,
    'flex': flex_attention_impl,
}


def get_attn_impl(attn_impl, dropout=0.0):
    if attn_impl not in ATTN_IMPLS:
        raise ValueError(f'unknown attn_impl {attn_impl!r}, expected one of {list(ATTN_IMPLS)}')
    if attn_impl == 'flex' and dropout > 0:
        # silently skipping it would make flex runs incomparable with the others
        raise ValueError('attn_impl="flex" does not support attention dropout; set dropout to 0')
    return ATTN_IMPLS[attn_impl]
