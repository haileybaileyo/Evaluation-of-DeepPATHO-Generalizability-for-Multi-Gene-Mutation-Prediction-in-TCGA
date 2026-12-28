"""Download the slides of a GDC manifest over HTTPS (open-access TCGA files, no token needed).

Used when gdc-client is not installed. Resumable: finished files are skipped, partial files
are continued with an HTTP Range request. Layout: <out>/<file_id>/<file_name>.

Usage:
    python -m deeppatho_gen.data.download_gdc --manifest data/raw/gdc_manifest_tumor_frozen_250.csv \
        --out data/raw/svs_tumor_frozen --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

GDC_DATA = "https://api.gdc.cancer.gov/data"


def fetch(row, out: Path, retries: int = 5) -> str:
    d = out / row.file_id
    d.mkdir(parents=True, exist_ok=True)
    final, part = d / row.file_name, d / (row.file_name + ".part")
    if final.exists() and final.stat().st_size == row.file_size:
        return "skip"
    for _ in range(retries):
        try:
            have = part.stat().st_size if part.exists() else 0
            hdr = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(f"{GDC_DATA}/{row.file_id}", headers=hdr, stream=True, timeout=60) as r:
                if r.status_code == 416:
                    have = 0; part.unlink(missing_ok=True); continue
                r.raise_for_status()
                with open(part, "ab" if (have and r.status_code == 206) else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if part.stat().st_size == row.file_size:
                part.replace(final)
                return "ok"
        except requests.RequestException:
            continue
    return "FAILED"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    df, out = pd.read_csv(a.manifest), Path(a.out)
    rows = list(df.itertuples())
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(lambda r: fetch(r, out), rows):
            done += 1
            if res == "FAILED" or done % 10 == 0:
                print(f"{done}/{len(rows)} {res}", flush=True)
    bad = [r.file_id for r in rows if not (out / r.file_id / r.file_name).exists()]
    print(f"finished; missing {len(bad)}", flush=True)


if __name__ == "__main__":
    main()
