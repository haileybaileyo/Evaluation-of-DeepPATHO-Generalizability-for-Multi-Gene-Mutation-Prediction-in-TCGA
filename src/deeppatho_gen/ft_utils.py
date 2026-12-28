"""Helpers for the overfitting experiments in scripts/egfr_uni2h_ft2.py (timm ViT)."""
import torch.nn as nn
from timm.layers import DropPath


def set_drop_path(model, rate):
    """Stochastic depth, linearly 0 -> rate over the blocks (timm Block has drop_path1/2). Only active in model.train() mode."""
    n = len(model.blocks)
    for i, blk in enumerate(model.blocks):
        r = rate * i / max(n - 1, 1)
        blk.drop_path1 = DropPath(r) if r > 0 else nn.Identity(); blk.drop_path2 = DropPath(r) if r > 0 else nn.Identity()


def llrd_groups(model, base_lr, decay, weight_decay=1e-2):
    """Layer-wise lr decay: final norm / top block get base_lr, each block further down is multiplied by `decay`, patch/pos/reg embeddings get base_lr*decay^(depth+1)."""
    depth = len(model.blocks); groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        layer = int(name.split(".")[1]) + 1 if name.startswith("blocks.") else (depth + 1 if name.startswith(("norm", "fc_norm")) else 0)
        groups.setdefault(layer, []).append(p)
    return [dict(params=ps, lr=base_lr * decay ** (depth + 1 - l) if l <= depth else base_lr, weight_decay=weight_decay) for l, ps in sorted(groups.items())]
