"""CAMIL (Fourkioti et al., ICLR 2024, arXiv 2305.05314) re-implemented in PyTorch from the paper and the official TensorFlow code
(github.com/olgarithmics/ICLR_CAMIL: models/camil.py, models/custom_layers.py). One bag = one slide: features (n, D) + 8-neighbour index (n, 8).

  h  = ReLU(Linear(D, 512)(x))                                   input projection (assumed from the code's 'expanded input')
  t  = h + Nystrom(LN(h))        dim 512, 8 heads x 64, 256 landmarks, 6 pinv iterations  (global branch, residual)
  q,k = Linear(t) -> 256 ; e_ij = <q_i, k_j>/sqrt(256) for the 8 neighbours j of tile i ; alpha_i = sum_j s_ij e_ij ;
  s_ij = exp(-||x_i - x_j||^2 / D) on standardised features (paper Eq. 3 with a dimension-normalised distance: our choice)
  a  = softmax_i(alpha_i) ; xl = a * Linear(512)(h)                local branch (NeighborAggregator)
  wei = sigmoid(-xl) ; xo = 2 xl wei^2 + 2 t (1 - wei^2)           gated fusion, as in the official encoder
  k_alpha = softmax_i(gated attention(xo), 128) ; z = sum_i k_alpha_i xo_i ; logit = Linear(512, 1)(z)       (Last_Sigmoid, sum pooling)
Not in the official code and added by us: BCE pos_weight (class weighting, prof 10/30). Official training: Adam lr 2e-4, L2 1e-5, ReduceLROnPlateau
(patience 10, factor 0.2), 30 epochs, early stopping 20 on validation loss, batch size 1.
"""
import torch
import torch.nn as nn
from nystrom_attention import NystromAttention

OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def neighbour_index(coords):
    """coords (n,2) int top-left tile positions -> (n,8) long index of the 8 grid neighbours, -1 where no tile exists. Grid step = smallest coordinate gap."""
    import numpy as np
    c = np.asarray(coords, dtype=np.int64)
    gaps = [np.diff(np.unique(c[:, k])) for k in (0, 1)]
    step = int(min(g.min() for g in gaps if len(g)))
    key = {(int(x), int(y)): i for i, (x, y) in enumerate(c)}
    out = np.full((len(c), 8), -1, dtype=np.int64)
    for i, (x, y) in enumerate(c):
        for j, (dx, dy) in enumerate(OFFS):
            out[i, j] = key.get((int(x) + dx * step, int(y) + dy * step), -1)
    return out


class GatedAttnPool(nn.Module):
    def __init__(self, d, h=128):
        super().__init__(); self.v, self.u, self.w = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, 1, bias=False)

    def forward(self, x):
        return self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x))).softmax(0)


class CAMIL(nn.Module):
    def __init__(self, din, d=512, dqk=256, landmarks=256):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(din, d), nn.ReLU())
        self.ln = nn.LayerNorm(d)
        self.nys = NystromAttention(dim=d, dim_head=64, heads=8, num_landmarks=landmarks, pinv_iterations=6)
        self.q, self.k, self.v = nn.Linear(d, dqk), nn.Linear(d, dqk), nn.Linear(d, d)
        self.pool, self.cls, self.dqk = GatedAttnPool(d), nn.Linear(d, 1), dqk

    def forward(self, x, nbr):
        """x (n, D) standardised, nbr (n, 8) long (-1 = none) -> logit"""
        h = self.proj(x)
        t = h + self.nys(self.ln(h)[None])[0]
        q, k, v = self.q(t), self.k(t), self.v(h)
        m = nbr >= 0; j = nbr.clamp_min(0)
        e = (q[:, None, :] * k[j]).sum(-1) / self.dqk ** 0.5                      # (n, 8)
        s = torch.stack([torch.exp(-((x - x[j[:, c]]) ** 2).mean(-1)) for c in range(8)], 1)  # exp(-||xi-xj||^2 / D)
        alpha = (e * s * m).sum(1)
        xl = alpha.softmax(0)[:, None] * v
        wei2 = torch.sigmoid(-xl) ** 2
        xo = 2 * xl * wei2 + 2 * t * (1 - wei2)
        return self.cls((self.pool(xo) * xo).sum(0, keepdim=True)).squeeze()
