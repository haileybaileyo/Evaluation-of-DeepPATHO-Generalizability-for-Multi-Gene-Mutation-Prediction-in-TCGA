"""Group assignment for the professor-provided TCGA-LUAD EGFR labels (Yang Jung-wook, 2026-10; data/raw/egfr_prof/raw_egfr_by_patient.csv,
which holds the raw EGFR variant strings of the xlsx 'low risk > 24 yrs DFS' sheet).

The xlsx has NO per-patient group column, only variant strings plus a tally (E19del 20, L858R 21, E20ins 3, E18ins 3, G719X 3, L861Q 1, unknown 13).
Rule used here (reproduces E19del = 20 and L858R = 21 exactly; rare/unknown differ by one patient from the tally -> to be confirmed by the professor):
  blank                                          -> WT
  contains L858R (also with T790M / L62R)         -> L858R
  contains E746_/L747_ ... del  (exon 19 del)     -> E19del  (incl. K754E; L747_E749del)
  A767_V769dup, H773dup (exon 20 ins)             -> rare (E20ins);  E709_* -> rare (E18ins);  G719* (also with S768I) -> rare (G719X); L861Q alone -> rare (L861Q)
  anything else (passenger / unknown function / other compounds / T751_I759delinsN, K754_I759del)  -> unknown  (excluded from training and from WT)
Output: data/raw/egfr_prof/groups.csv  (case_id, slide, egfr_variants, group, binary_label)
    python scripts/build_egfr_prof_labels.py
"""
import re
import pandas as pd

t = pd.read_csv("data/raw/egfr_prof/raw_egfr_by_patient.csv", dtype=str).fillna("")


def group(s):
    vs = [x.strip() for x in s.split(";") if x.strip()]
    if not vs:
        return "WT"
    if "L858R" in vs:
        return "L858R"
    if any(re.match(r"^(E746|L747)_", v) and "del" in v for v in vs):
        return "E19del"
    if any(v in ("A767_V769dup", "H773dup") for v in vs):
        return "rare"
    if any(v.startswith("E709") for v in vs) or any(v.startswith("G719") for v in vs):
        return "rare"
    if vs == ["L861Q"]:
        return "rare"
    return "unknown"


t["group"] = t.egfr_variants.map(group)
t["binary_label"] = t.group.map({"WT": 0, "E19del": 1, "L858R": 1})  # NaN = not used in the binary task (rare / unknown)
t.to_csv("data/raw/egfr_prof/groups.csv", index=False)
print(t.group.value_counts().to_string())
