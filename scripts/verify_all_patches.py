"""Verify data/processed/patch_all_20x against the slide manifest and the older patch caches (run after extract_all_patches.py).
    PYTHONPATH=src python scripts/verify_all_patches.py
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

out = Path("data/processed/patch_all_20x")
man = pd.read_csv("data/raw/gdc_manifest.csv")
idx = pd.read_csv("data/processed/patch_cache/index.csv")
old = torch.load("data/processed/uni2h_embeddings_egfr.pt", map_location="cpu")
assert list(old["file_id"]) == idx.file_id.tolist()
old_emb = old["local_emb"].float().numpy()
mm = np.memmap("data/processed/patch_cache/local.u8", dtype=np.uint8, mode="r", shape=(len(idx), 256, 256, 3))
tum = pd.read_csv("data/processed/patch_coords_tumor_only.csv")
raw = pd.read_csv("data/processed/patch_coords.csv")
rng = np.random.default_rng(0)
problems, rows, cos_all, pix_all = [], [], [], []
for k, fid in enumerate(man.file_id):
    f_npz, f_jpg = out / f"{fid}.npz", out / f"{fid}.jpgs"
    if not (f_npz.exists() and f_jpg.exists()):
        problems.append((fid, "missing file")); continue
    z = np.load(f_npz)
    cx, cy, off, ln, emb = z["center_x"], z["center_y"], z["offset"], z["length"], z["emb"]
    n = len(cx)
    if n == 0:
        problems.append((fid, "zero patches")); continue
    if not (len(cy) == len(off) == len(ln) == len(emb) == len(z["tissue_fraction"]) == n and emb.shape[1] == 1536):
        problems.append((fid, "array lengths differ"))
    if off[0] != 0 or not np.array_equal(off[1:], np.cumsum(ln)[:-1]) or int(ln.sum()) != f_jpg.stat().st_size:
        problems.append((fid, "offsets/size mismatch"))
    e = emb.astype(np.float32)
    if not np.isfinite(e).all() or (np.abs(e).sum(1) == 0).any():
        problems.append((fid, "bad embeddings"))
    pos = pd.Series(np.arange(n), index=pd.MultiIndex.from_arrays([cx, cy]))
    if not pos.index.is_unique:
        problems.append((fid, "duplicate positions"))
    blob = np.memmap(f_jpg, dtype=np.uint8, mode="r")
    # every JPEG starts with FFD8 and ends with FFD9
    if not ((blob[off] == 0xFF).all() and (blob[off + 1] == 0xD8).all() and (blob[off + ln - 2] == 0xFF).all() and (blob[off + ln - 1] == 0xD9).all()):
        problems.append((fid, "broken JPEG markers"))
    read = lambda i: np.asarray(Image.open(io.BytesIO(blob[off[i]:off[i] + ln[i]].tobytes())))
    for i in np.unique(np.r_[0, n - 1, rng.integers(0, n, 6)]):
        if read(i).shape != (256, 256, 3):
            problems.append((fid, f"decode {i}"))
    miss = {}
    for name, df in (("cache", idx[idx.file_id == fid]), ("tumor", tum[tum.file_id == fid]), ("coords", raw[raw.file_id == fid])):
        j = pos.reindex(pd.MultiIndex.from_arrays([df.center_x, df.center_y]))
        miss[name] = int(j.isna().sum())
        if name == "cache" and len(df) and not miss[name]:
            j = j.values.astype(int); a, b = e[j], old_emb[df.row_id.values]
            c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)); cos_all.append(c)
            for s in rng.integers(0, len(df), 2):
                pix_all.append(np.abs(read(j[s]).astype(int) - mm[df.row_id.values[s]].astype(int)).mean())
    if any(miss.values()):
        problems.append((fid, f"old positions missing {miss}"))
    rows.append(dict(file_id=fid, case_id=man.case_id[k], patches=n, bytes=int(ln.sum())))
    if (k + 1) % 50 == 0:
        print(k + 1, "checked, problems", len(problems), flush=True)
r = pd.DataFrame(rows); r.to_csv("runs/extract/per_slide.csv", index=False)
c = np.concatenate(cos_all)
print(f"slides {len(r)}/{len(man)} | patches {r.patches.sum()} | per slide min {r.patches.min()} median {r.patches.median():.0f} max {r.patches.max()}")
print(f"cached patches matched {len(c)}/{len(idx)} | cos min {c.min():.5f} mean {c.mean():.6f} | JPEG abs pixel diff mean {np.mean(pix_all):.2f} max {np.max(pix_all):.2f} (n={len(pix_all)})")
print("old coords in manifest:", raw.file_id.isin(man.file_id).sum(), "/", len(raw), "| tumor-only", tum.file_id.isin(man.file_id).sum(), "/", len(tum))
print("PROBLEMS", len(problems))
for p in problems[:40]:
    print(p)
