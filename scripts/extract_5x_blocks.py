"""Save the 5x image of every region needed by a 5x patch at ANY position of data/processed/patch_all_20x, once, as 256x256 JPEG (q90) blocks.
Per slide (resumable; the .npz is written last):
    <out>/<file_id>.jpgs  concatenated JPEG bytes
    <out>/<file_id>.npz   bx, by (block column/row on the 5x grid), offset, length, downsample (level-0 px per 5x px)
read_5x(file_id, cx, cy) rebuilds the 256x256 5x patch centred at level-0 (cx, cy), as preprocessing/tile_wsi.read_patch at GLOBAL_MAG.

    PYTHONPATH=src python scripts/extract_5x_blocks.py [--limit 3] [--workers 14]
"""
import argparse, io, os, shutil, sys, time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "src")
from deeppatho_gen.preprocessing import tile_wsi as T  # noqa: E402

B, PAD, QUALITY, MIN_FREE_GB = 256, 8, 90, 60
SRC, OUT = Path("data/processed/patch_all_20x"), Path("data/processed/patch_all_5x")


@lru_cache(maxsize=64)
def _index(fid, out):
    z = np.load(Path(out) / f"{fid}.npz")
    pos = {(int(x), int(y)): (int(o), int(n)) for x, y, o, n in zip(z["bx"], z["by"], z["offset"], z["length"])}
    return pos, float(z["downsample"]), np.memmap(Path(out) / f"{fid}.jpgs", dtype=np.uint8, mode="r")


def read_5x(fid, cx, cy, out=OUT):
    pos, ds, blob = _index(fid, str(out))
    ext = round(B * ds); x0 = round((int(cx) - ext // 2) / ds); y0 = round((int(cy) - ext // 2) / ds)
    patch = np.zeros((B, B, 3), np.uint8)
    for by in range(y0 // B, (y0 + B - 1) // B + 1):
        for bx in range(x0 // B, (x0 + B - 1) // B + 1):
            o, n = pos[(bx, by)]  # KeyError = region was not saved
            a = np.asarray(Image.open(io.BytesIO(blob[o:o + n].tobytes())))
            xa, xb = max(x0, bx * B), min(x0 + B, (bx + 1) * B); ya, yb = max(y0, by * B), min(y0 + B, (by + 1) * B)
            patch[ya - y0:yb - y0, xa - x0:xb - x0] = a[ya - by * B:yb - by * B, xa - bx * B:xb - bx * B]
    return patch


def one(job):
    fid, path, out = job
    out = Path(out)
    try:
        z = np.load(SRC / f"{fid}.npz")
        sl = T.openslide.OpenSlide(path); ds = T.SlideGeometry.from_slide(sl).global_downsample
        level = sl.get_best_level_for_downsample(ds); lds = sl.level_downsamples[level]
        ext = round(B * ds); x0 = np.round((z["center_x"] - ext // 2) / ds).astype(int); y0 = np.round((z["center_y"] - ext // 2) / ds).astype(int)
        need = set()
        for dx in (0, B - 1):
            for dy in (0, B - 1):
                need.update(zip(((x0 + dx) // B).tolist(), ((y0 + dy) // B).tolist()))
        need = sorted(need, key=lambda p: (p[1], p[0]))
        size = B + 2 * PAD; read = round(size * ds / lds)
        length = []
        with open(out / f"{fid}.jpgs.tmp", "wb") as f:
            for bx, by in need:  # read with a margin so that resizing has real neighbours at block edges
                r = sl.read_region((round((bx * B - PAD) * ds), round((by * B - PAD) * ds)), level, (read, read)).convert("RGB")
                r = r.resize((size, size)).crop((PAD, PAD, PAD + B, PAD + B))
                b = io.BytesIO(); r.save(b, "JPEG", quality=QUALITY); f.write(b.getvalue()); length.append(len(b.getvalue()))
        sl.close()
        os.replace(out / f"{fid}.jpgs.tmp", out / f"{fid}.jpgs")
        length = np.array(length, np.int64); offset = np.r_[0, np.cumsum(length)[:-1]].astype(np.int64)
        with open(out / f"{fid}.npz.tmp", "wb") as f:
            np.savez(f, bx=np.array([p[0] for p in need]), by=np.array([p[1] for p in need]), offset=offset, length=length, downsample=ds)
        os.replace(out / f"{fid}.npz.tmp", out / f"{fid}.npz")
        return fid, len(need), int(length.sum()), None
    except Exception as e:  # report and continue with the next slide
        return fid, 0, 0, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT)); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv("data/raw/gdc_manifest.csv")
    jobs = [(r.file_id, f"data/raw/svs/{r.file_id}/{r.file_name}", str(out)) for r in man.itertuples() if not (out / f"{r.file_id}.npz").exists()]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(man)} slides in manifest, {len(jobs)} to do", flush=True)
    t0, n_blk, n_byte, failed = time.time(), 0, 0, []
    with Pool(a.workers) as pool:
        for i, (fid, n, size, err) in enumerate(pool.imap_unordered(one, jobs), 1):
            if err:
                failed.append(fid); print("FAILED", fid, err, flush=True); continue
            n_blk += n; n_byte += size
            print(f"{i}/{len(jobs)} {fid} blocks {n} | total {n_byte / 1e9:.2f} GB | elapsed {(time.time() - t0) / 3600:.2f} h", flush=True)
            if shutil.disk_usage(out).free < MIN_FREE_GB * 1e9:
                sys.exit(f"STOP: less than {MIN_FREE_GB} GB free")
    print(f"FINISHED: {len(jobs) - len(failed)} ok, {len(failed)} failed {failed}", flush=True)


if __name__ == "__main__":
    main()
