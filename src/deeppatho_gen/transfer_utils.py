"""Shared helpers to start an EGFR run from pretrained backbone weights (e.g. from cox_pretrain.py).

Two optional config keys, both absent in every earlier config (so earlier runs are unchanged):

  init_from: path/to/backbone_init.pt   load these weights (everything except the output layer)
  freeze_backbone: true                 train only the output layer; the rest stays fixed AND in
                                        eval mode (BatchNorm statistics and dropout do not change)
"""
from __future__ import annotations

import types

import torch


def apply_transfer(model: torch.nn.Module, cfg: dict, head_name: str, device) -> None:
    init = cfg.get("init_from")
    if init:
        sd = torch.load(init, map_location=device)
        res = model.load_state_dict(sd, strict=False)
        unexpected = list(res.unexpected_keys)
        missing_non_head = [k for k in res.missing_keys if not k.startswith(head_name + ".")]
        print(f"init_from {init}: loaded {len(sd)} tensors; unexpected={len(unexpected)}; "
              f"missing outside the head={len(missing_non_head)} (both must be 0)", flush=True)
        assert not unexpected and not missing_non_head, "pretrained weights do not match this model"

    if cfg.get("freeze_backbone"):
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(head_name + ".")
        head = model.get_submodule(head_name)
        orig_train = model.train

        def train(self, mode: bool = True):
            orig_train(mode)
            if mode:  # frozen part: eval mode (fixed BatchNorm stats, no dropout); only the head trains
                for m in self.modules():
                    m.eval()
                head.train(True)
            return self

        model.train = types.MethodType(train, model)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"freeze_backbone: {n_train / 1e6:.3f}M trainable parameters (head only)", flush=True)


def trainable(model: torch.nn.Module):
    return [p for p in model.parameters() if p.requires_grad]
