"""Extract EVERY 20x 256px tissue patch (>=20% tissue, same grid as preprocessing/tile_wsi.py, no cap, no tumor filter) from the DX slides,
saving per slide (resumable; the .npz is written last and marks the slide as done):
    <out>/<file_id>.jpgs  concatenated JPEG (quality 90) bytes
    <out>/<file_id>.npz   center_x, center_y (level-0), tissue_fraction, offset, length (into .jpgs), emb (N,1536) fp16 UNI2-h from the RAW pixels
Embedding preprocessing equals cache_uni2_embeddings.py (256 -> 224 bilinear, ImageNet mean/std).

    PYTHONPATH=src python scripts/extract_all_patches.py [--limit 3] [--workers 10]
Read one patch:  Image.open(io.BytesIO(blob[offset[i]:offset[i]+length[i]]))
"""
import argparse, io, os, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, "src")
from deeppatho_gen.cache_uni2_embeddings import load_uni2h  # noqa: E402
from deeppatho_gen.preprocessing import tile_wsi as T  # noqa: E402

CHUNK, MIN_TISSUE, QUALITY, MIN_FREE_GB = 128, 0.20, 90, 60


class Slides(IterableDataset):
    def __init__(self, jobs):
        self.jobs = jobs

    def __iter__(self):
        w = get_worker_info()
        for fid, path in self.jobs[w.id::w.num_workers] if w else self.jobs:
            try:
                yield from self.tile(fid, path)
            except Exception as e:  # report and continue with the next slide
                yield dict(fid=fid, error=repr(e))

    def tile(self, fid, path):
        sl = T.openslide.OpenSlide(path); geom = T.SlideGeometry.from_slide(sl); W, H = sl.dimensions
        step = geom.local_step_level0(); margin = geom.global_extent_level0() // 2; mask = T.ThumbnailTissueMask(sl); coarse = max(0.0, MIN_TISSUE - 0.15)
        px, jp, meta = [], [], []
        for cy in range(margin, H - margin, step):
            for cx in range(margin, W - margin, step):
                if mask.coarse_tissue_fraction(cx, cy, step) < coarse:
                    continue
                a = T.read_patch(sl, cx, cy, geom.local_downsample); frac = T.tissue_fraction(a)
                if frac < MIN_TISSUE:
                    continue
                b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=QUALITY)
                px.append(a); jp.append(b.getvalue()); meta.append((cx, cy, frac))
                if len(px) == CHUNK:
                    yield dict(fid=fid, px=torch.from_numpy(np.stack(px)), jp=jp, meta=meta); px, jp, meta = [], [], []
        if px:
            yield dict(fid=fid, px=torch.from_numpy(np.stack(px)), jp=jp, meta=meta)
        sl.close()
        yield dict(fid=fid, done=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/patch_all_20x"); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv("data/raw/gdc_manifest.csv")
    jobs = [(r.file_id, f"data/raw/svs/{r.file_id}/{r.file_name}") for r in man.itertuples()]
    todo = [j for j in jobs if not (out / f"{j[0]}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(jobs)} slides in manifest, {len(todo)} to do", flush=True)
    if not todo:
        return
    dev = torch.device("cuda"); model = load_uni2h().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    dl = DataLoader(Slides(todo), batch_size=None, num_workers=min(a.workers, len(todo)), prefetch_factor=4, worker_init_fn=lambda _: torch.set_num_threads(1))
    buf, t0, n_done, n_pat, failed = {}, time.time(), 0, 0, []
    for it in dl:
        fid = it["fid"]
        if "error" in it:
            failed.append(fid); buf.pop(fid, None); n_done += 1; print("FAILED", fid, it["error"], flush=True); continue
        s = buf.setdefault(fid, dict(emb=[], jp=[], meta=[]))
        if "done" not in it:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                x = it["px"].to(dev).permute(0, 3, 1, 2).float() / 255
                x = (F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) - mean) / std
                s["emb"].append(model(x).float().cpu().half().numpy())
            s["jp"] += it["jp"]; s["meta"] += it["meta"]; continue
        s = buf.pop(fid)
        if shutil.disk_usage(out).free < MIN_FREE_GB * 1e9:
            sys.exit(f"STOP: less than {MIN_FREE_GB} GB free")
        length = np.array([len(b) for b in s["jp"]], np.int64); offset = np.r_[0, np.cumsum(length)[:-1]].astype(np.int64) if len(length) else length
        with open(out / f"{fid}.jpgs.tmp", "wb") as f:
            for b in s["jp"]:
                f.write(b)
        os.replace(out / f"{fid}.jpgs.tmp", out / f"{fid}.jpgs")
        m = np.array(s["meta"], float).reshape(-1, 3); emb = np.concatenate(s["emb"]) if s["emb"] else np.zeros((0, 1536), np.float16)
        assert len(emb) == len(m) == len(length) and np.isfinite(emb.astype(np.float32)).all()
        with open(out / f"{fid}.npz.tmp", "wb") as f:
            np.savez(f, center_x=m[:, 0].astype(np.int64), center_y=m[:, 1].astype(np.int64), tissue_fraction=m[:, 2].astype(np.float32), offset=offset, length=length, emb=emb)
        os.replace(out / f"{fid}.npz.tmp", out / f"{fid}.npz")
        n_done += 1; n_pat += len(m); el = time.time() - t0
        print(f"{n_done}/{len(todo)} {fid} patches {len(m)} | total {n_pat} | {n_pat / el:.0f} patches/s | elapsed {el / 3600:.2f} h", flush=True)
    print(f"FINISHED: {n_done - len(failed)} ok, {len(failed)} failed {failed}", flush=True)


if __name__ == "__main__":
    main()
