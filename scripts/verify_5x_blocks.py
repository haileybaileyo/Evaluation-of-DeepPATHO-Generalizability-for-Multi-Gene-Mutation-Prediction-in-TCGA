"""Check data/processed/patch_all_5x: every position of patch_all_20x is covered, and rebuilt patches match the old 5x cache (patch_cache/global.u8).
    PYTHONPATH=src python scripts/verify_5x_blocks.py [--partial]
"""
import io, sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "scripts")
from extract_5x_blocks import B, OUT, SRC, read_5x  # noqa: E402

partial = "--partial" in sys.argv
man = pd.read_csv("data/raw/gdc_manifest.csv"); idx = pd.read_csv("data/processed/patch_cache/index.csv")
mm = np.memmap("data/processed/patch_cache/global.u8", dtype=np.uint8, mode="r", shape=(len(idx), B, B, 3))
rng = np.random.default_rng(0)
problems, diff, base, done, total_pos, total_byte = [], [], [], 0, 0, 0
for fid in man.file_id:
    if not (OUT / f"{fid}.npz").exists():
        if not partial:
            problems.append((fid, "missing"))
        continue
    done += 1
    z, s = np.load(OUT / f"{fid}.npz"), np.load(SRC / f"{fid}.npz")
    off, ln, ds = z["offset"], z["length"], float(z["downsample"])
    blob = np.memmap(OUT / f"{fid}.jpgs", dtype=np.uint8, mode="r"); total_byte += len(blob)
    if off[0] != 0 or not np.array_equal(off[1:], np.cumsum(ln)[:-1]) or int(ln.sum()) != len(blob):
        problems.append((fid, "offsets/size mismatch"))
    if not ((blob[off] == 0xFF).all() and (blob[off + 1] == 0xD8).all() and (blob[off + ln - 2] == 0xFF).all() and (blob[off + ln - 1] == 0xD9).all()):
        problems.append((fid, "broken JPEG markers"))
    have = set(zip(z["bx"].tolist(), z["by"].tolist()))
    ext = round(B * ds); x0 = np.round((s["center_x"] - ext // 2) / ds).astype(int); y0 = np.round((s["center_y"] - ext // 2) / ds).astype(int)
    total_pos += len(x0)
    miss = sum(((x + dx) // B, (y + dy) // B) not in have for x, y in zip(x0.tolist(), y0.tolist()) for dx in (0, B - 1) for dy in (0, B - 1))
    if miss:
        problems.append((fid, f"{miss} corners not covered"))
    df = idx[idx.file_id == fid]
    for r in df.iloc[rng.choice(len(df), min(len(df), 300 if partial else 10), replace=False)].itertuples():
        old = mm[r.row_id]; new = read_5x(fid, r.center_x, r.center_y)
        diff.append(np.abs(new.astype(int) - old.astype(int)).mean())
        b = io.BytesIO(); Image.fromarray(np.array(old)).save(b, "JPEG", quality=90)  # reference: loss from JPEG alone
        base.append(np.abs(np.asarray(Image.open(b)).astype(int) - old.astype(int)).mean())
diff, base = np.array(diff), np.array(base)
print(f"slides {done}/{len(man)} | positions covered-check {total_pos} | size {total_byte / 1e9:.2f} GB")
print(f"5x patches compared with old cache: {len(diff)} | abs pixel diff mean {diff.mean():.2f} p99 {np.percentile(diff, 99):.2f} max {diff.max():.2f} | JPEG-only reference mean {base.mean():.2f} max {base.max():.2f}")
print("PROBLEMS", len(problems))
for p in problems[:40]:
    print(p)
