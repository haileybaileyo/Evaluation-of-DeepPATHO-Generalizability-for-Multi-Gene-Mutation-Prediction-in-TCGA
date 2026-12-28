"""Frozen UNI2-h (MahmoodLab/UNI2-h, ViT-H/14 + SwiGLU, 1536-d) embedding of the SAME 158,629 20x tumor patches whose UNI v1 embeddings are in
data/processed/uni_embeddings_egfr.pt (same row order as data/processed/patch_cache/index.csv). Output: data/processed/uni2h_embeddings_egfr.pt
(dict local_emb (N,1536) fp16, file_id, case_id, label). Same preprocessing as the UNI v1 path (256 -> 224 bilinear, ImageNet mean/std).

    PYTHONPATH=src python -m deeppatho_gen.cache_uni2_embeddings [--limit 512]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tqdm import tqdm

CACHE, P = Path("data/processed/patch_cache"), 256


def load_uni2h():
    m = timm.create_model("vit_giant_patch14_224", img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                          mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
                          reg_tokens=8, dynamic_img_size=True)
    m.load_state_dict(torch.load(hf_hub_download("MahmoodLab/UNI2-h", "pytorch_model.bin"), map_location="cpu"), strict=True)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/uni2h_embeddings_egfr.pt")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="embed only the first N rows (smoke test)")
    a = ap.parse_args()
    idx = pd.read_csv(CACHE / "index.csv"); n = len(idx); m_rows = a.limit or n
    mm = np.memmap(CACHE / "local.u8", dtype=np.uint8, mode="r", shape=(n, P, P, 3))
    dev = torch.device("cuda"); model = load_uni2h().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = torch.empty(m_rows, 1536, dtype=torch.float16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in tqdm(range(0, m_rows, a.batch_size)):
            x = torch.from_numpy(mm[i:i + a.batch_size]).to(dev).permute(0, 3, 1, 2).float() / 255
            x = (F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) - mean) / std
            out[i:i + len(x)] = model(x).float().cpu().half()
    print("finite:", bool(torch.isfinite(out.float()).all()), "mean norm:", float(out.float().norm(dim=1).mean()))
    torch.save({"local_emb": out, "file_id": idx.file_id.tolist()[:m_rows], "case_id": idx.case_id.tolist()[:m_rows], "label": torch.tensor(idx.label.values[:m_rows])}, a.out)
    print("wrote", a.out, tuple(out.shape))


if __name__ == "__main__":
    main()
