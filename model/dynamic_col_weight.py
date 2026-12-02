import torch


class DynamicColWeight:
    """
    Per-column loss weights from each column's current loss: weight_k is proportional
    to L_k(t) ** alpha, so columns with a higher loss get more weight and low-loss
    ones less. Iterations are grouped into consecutive non-overlapping windows of
    `window` iterations, each yielding the per-column mean loss over it as L_k(t):
    the weights stay 1 through the first window, and at the end of every later window
    they are recomputed, staying fixed in between. Weights are renormalized to
    sum to K (keeping the loss scale of the all-ones case), floored at w_min (no
    upper cap), then renormalized again, so a weight can end slightly below the
    floor.

    All state lives on-device and update() only issues in-place tensor ops,
    branching solely on the host-side step counter, so it never forces a GPU->CPU
    sync. Weights computed at the end of a window are used from the next step on.
    """

    def __init__(self, n_cols, alpha, window, device, w_min=0.01, eps=1e-12):
        assert window >= 1
        self.n_cols = n_cols
        self.alpha = alpha
        self.window = window
        self.w_min = w_min
        self.eps = eps
        self.step = 0

        # the same tensor object is fed to the (possibly compiled) loss every step,
        # so it is only ever updated in place
        self.weights = torch.ones(n_cols, device=device)
        self.win_sum = torch.zeros(n_cols, device=device)
        self.win_count = torch.zeros(n_cols, device=device)
        self.lt = torch.ones(n_cols, device=device)

    @torch.no_grad()
    def update(self, col_loss, col_present):
        # col_loss:    (K,), detached per-column loss of this step
        # col_present: (K,) bool, whether each column had any real char in the batch;
        #              absent columns contribute nothing to the window means
        col_loss = col_loss.float()
        present = col_present.to(col_loss.dtype)

        self.win_sum += col_loss * present
        self.win_count += present
        self.step += 1
        if self.step % self.window != 0:
            return

        seen = self.win_count > 0
        win_mean = self.win_sum / self.win_count.clamp(min=1)
        if self.step == self.window:
            # a column never seen in the first window starts at the mean loss of the
            # seen ones, so it is neither weighted up nor down until real data arrives
            self.lt.copy_(win_mean.sum() / seen.sum().clamp(min=1))
        # a column absent for the whole window keeps its previous L_t
        self.lt.copy_(torch.where(seen, win_mean, self.lt))
        self.win_sum.zero_()
        self.win_count.zero_()

        if self.step == self.window:
            return

        w = self.lt.clamp(min=self.eps) ** self.alpha
        w = w * (self.n_cols / w.sum())
        w = w.clamp(min=self.w_min)
        self.weights.copy_(w * (self.n_cols / w.sum()))
