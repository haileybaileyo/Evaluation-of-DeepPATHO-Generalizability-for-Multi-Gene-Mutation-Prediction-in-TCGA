"""Survival-analysis preprocessing for the Cox pretraining arm.

Builds ONE patient-level table used by every survival experiment:

    data/processed/survival_labels.csv
        case_id, os_months, os_event (1 = death, 0 = censored), age, stage, EGFR, has_survival,
        split_42 ... split_46  (train/val/test, the SAME patient splits used by the EGFR arms)

Source: cBioPortal TCGA-LUAD PanCancer Atlas (luad_tcga_pan_can_atlas_2018), patient-level clinical
data (OS_MONTHS, OS_STATUS). Cox-model conventions used downstream:
  * time = OS_MONTHS, event = 1 for "1:DECEASED" (0 for "0:LIVING" = right-censored)
  * patients without OS data, or with a non-positive time, get has_survival = 0 and are never used
    for survival training (they still take part in the EGFR task)
  * a patient's survival label is attached to every patch of that patient (label broadcasting,
    exactly like the EGFR label), so the patient-level splits stay leak-free

Usage:
    python -m deeppatho_gen.survival_data
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

from .dataset import stratified_case_level_split

STUDY = "luad_tcga_pan_can_atlas_2018"
SPLIT_SEEDS = [42, 43, 44, 45, 46]


def fetch_clinical() -> pd.DataFrame:
    url = f"https://www.cbioportal.org/api/studies/{STUDY}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
    rows = json.load(urllib.request.urlopen(req, timeout=120))
    d: dict[str, dict] = {}
    for r in rows:
        d.setdefault(r["patientId"], {})[r["clinicalAttributeId"]] = r["value"]
    return pd.DataFrame.from_dict(d, orient="index").rename_axis("case_id").reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coords", default="data/processed/patch_coords_tumor_only.csv")
    ap.add_argument("--labels", default="data/raw/mutation_labels.csv")
    ap.add_argument("--raw-out", default="data/raw/tcga_luad_clinical_os.csv")
    ap.add_argument("--out", default="data/processed/survival_labels.csv")
    args = ap.parse_args()

    raw = fetch_clinical()
    keep = [c for c in ["case_id", "OS_MONTHS", "OS_STATUS", "AGE", "AJCC_PATHOLOGIC_TUMOR_STAGE", "SEX"] if c in raw.columns]
    Path(args.raw_out).parent.mkdir(parents=True, exist_ok=True)
    raw[keep].to_csv(args.raw_out, index=False)
    print(f"downloaded clinical data for {len(raw)} patients -> {args.raw_out}")

    cases = sorted(set(pd.read_csv(args.coords, usecols=["case_id"]).case_id))
    egfr = pd.read_csv(args.labels).groupby("case_id")["EGFR"].max()
    case_labels = {c: int(egfr[c]) for c in cases}

    df = pd.DataFrame({"case_id": cases}).merge(raw[keep], on="case_id", how="left")
    df["os_months"] = pd.to_numeric(df["OS_MONTHS"], errors="coerce")
    df["os_event"] = df["OS_STATUS"].astype(str).str[0].map({"1": 1, "0": 0})
    df["age"] = pd.to_numeric(df.get("AGE"), errors="coerce")
    df["stage"] = df.get("AJCC_PATHOLOGIC_TUMOR_STAGE")
    df["EGFR"] = df.case_id.map(case_labels)
    df["has_survival"] = (df.os_months.notna() & df.os_event.notna() & (df.os_months > 0)).astype(int)
    for s in SPLIT_SEEDS:
        sp = stratified_case_level_split(cases, case_labels, 0.70, 0.15, s)
        df[f"split_{s}"] = df.case_id.map(sp)

    out = df[["case_id", "os_months", "os_event", "age", "stage", "EGFR", "has_survival"] + [f"split_{s}" for s in SPLIT_SEEDS]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    ok = out[out.has_survival == 1]
    print(f"\nwrote {args.out}: {len(out)} patients, {len(ok)} with usable survival, {int(ok.os_event.sum())} deaths, "
          f"{int((ok.os_event == 0).sum())} censored; median follow-up {ok.os_months.median():.1f} months")
    for s in SPLIT_SEEDS:
        g = out[out.has_survival == 1].groupby(f"split_{s}").agg(n=("case_id", "size"), deaths=("os_event", "sum"))
        print(f"split {s}: " + " | ".join(f"{k}: {int(r.n)} pts, {int(r.deaths)} deaths" for k, r in g.iterrows()))


if __name__ == "__main__":
    main()
