"""Decode every (20x, 5x) patch pair of the EGFR index ONCE into uint8 memmaps so CNN experiments stop re-reading .svs files.

The row set is the same for every split seed (cap_patches_per_slide does not depend on the split), so one cache serves
splits 42-46. Files (data/processed/patch_cache/): index.csv (row_id, slide_path, center, file_id, case_id),
local.u8 / global.u8 (N,256,256,3 uint8 each).

    PYTHONPATH=src python -m deeppatho_gen.cache_patches --workers 16
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .egfr_stratified_train import build_index
from .dataset import SlideGeometry
from .preprocessing.tile_wsi import read_patch

OUT = Path("data/processed/patch_cache")
P = 256


def work(args):
    slide_path, rows, n = args
    import openslide
    sl = openslide.OpenSlide(slide_path); geom = SlideGeometry.from_slide(sl)
    mm = {k: np.memmap(OUT / f"{k}.u8", dtype=np.uint8, mode="r+", shape=(n, P, P, 3)) for k in ("local", "global")}
    for rid, cx, cy in rows:
        mm["local"][rid] = read_patch(sl, cx, cy, geom.local_downsample)
        mm["global"][rid] = read_patch(sl, cx, cy, geom.global_downsample)
    for m in mm.values():
        m.flush()
    sl.close()
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/egfr_cv_scratch/mma/split43.yaml")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    df = build_index(cfg).drop(columns=["split"]).reset_index(drop=True)
    df.insert(0, "row_id", np.arange(len(df)))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "index.csv", index=False)
    n = len(df); print(f"{n} patch pairs, {n * P * P * 3 * 2 / 1e9:.1f} GB", flush=True)
    for k in ("local", "global"):
        np.memmap(OUT / f"{k}.u8", dtype=np.uint8, mode="w+", shape=(n, P, P, 3)).flush()
    jobs = [(sp, list(zip(g.row_id, g.center_x.astype(int), g.center_y.astype(int))), n) for sp, g in df.groupby("slide_path")]
    done = 0
    with Pool(a.workers) as pool:
        for i, c in enumerate(pool.imap_unordered(work, jobs), 1):
            done += c
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} slides, {done}/{n} patches", flush=True)
    (OUT / "DONE").write_text(str(n))


if __name__ == "__main__":
    main()
