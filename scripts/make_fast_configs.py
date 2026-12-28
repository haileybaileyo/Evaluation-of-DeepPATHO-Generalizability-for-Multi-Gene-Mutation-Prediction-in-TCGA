"""Write configs/fast/<exp>/split<s>.yaml for every experiment x split (fast_train.py). Edit EXPS to add experiments."""
from pathlib import Path
import yaml

BASE = dict(gene="EGFR", labels="data/raw/mutation_labels.csv", train_frac=0.7, val_frac=0.15, batch_size=32, lr=1e-4,
            weight_decay=0.0, max_epochs=40, early_stopping_patience=8, num_workers=6, seed=20240924,
            model=dict(backbone="deeppatho_mma_scratch", norm="batch"), color_aug="none", color_norm="none", rot90=False,
            sampler="slide_capped", train_label="any")


def upd(**kw):
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    for k, v in kw.items():
        if k.startswith("model_"):
            c["model"][k[6:]] = v
        else:
            c[k] = v
    return c


EXPS = {
    "base":      upd(),                                              # = arm A (DeepPATHO-style) re-run on the fast pipeline (cache + bf16)
    "gn":        upd(model_norm="group"),                            # BatchNorm -> GroupNorm
    "color":     upd(color_aug="od", rot90=True),                    # stain/OD jitter + rot90
    "inst":      upd(color_norm="instance"),                         # per-patch colour standardisation
    "bal":       upd(sampler="patient_balanced", patches_per_patient=100),
    "lr1e5":     upd(lr=1e-5),                                       # the paper's lr
    "act":       upd(train_label="act_all"),                         # other-only patients -> negative
    "combo":     upd(model_norm="group", color_aug="od", rot90=True, sampler="patient_balanced", patches_per_patient=100, lr=1e-5),
    "inc_base":  upd(model_backbone="inception_v3_scratch"),
    # round 2 (added 2026-10-21 after round-1 results): combine the colour-handling ingredients, replicate for training-seed noise, Inception + inst
    "gn_inst":    upd(model_norm="group", color_norm="instance"),
    "inst_color": upd(color_norm="instance", color_aug="od", rot90=True),
    "combo_inst": upd(model_norm="group", color_aug="od", rot90=True, sampler="patient_balanced", patches_per_patient=100, lr=1e-5, color_norm="instance"),
    "base_s2":    upd(seed=7),
    "inst_s2":    upd(color_norm="instance", seed=7),
    "combo_s2":   upd(model_norm="group", color_aug="od", rot90=True, sampler="patient_balanced", patches_per_patient=100, lr=1e-5, seed=7),
    "inc_inst":   upd(model_backbone="inception_v3_scratch", color_norm="instance"),
    # round 3 (2026-10-21): third seed for the best single factor, seed replication of the two-factor combos
    "inst_s3":       upd(color_norm="instance", seed=11),
    "gn_inst_s2":    upd(model_norm="group", color_norm="instance", seed=7),
    "inst_color_s2": upd(color_norm="instance", color_aug="od", rot90=True, seed=7),
    # round 4 (2026-10-22): third seed for the two-factor combos
    "gn_inst_s3":    upd(model_norm="group", color_norm="instance", seed=11),
    "inst_color_s3": upd(color_norm="instance", color_aug="od", rot90=True, seed=11),
    # round 5 (2026-10-22): equal seed counts for the baseline, and the activating-only label combined with colour normalisation
    "base_s3":     upd(seed=11),
    "inst_act":    upd(color_norm="instance", train_label="act_all"),
    "inst_act_s2": upd(color_norm="instance", train_label="act_all", seed=7),
    "inc_combo_s2": upd(model_backbone="inception_v3_scratch", model_norm="group", color_aug="od", rot90=True, sampler="patient_balanced", patches_per_patient=100, lr=1e-5, seed=7),
    "inc_combo": upd(model_backbone="inception_v3_scratch", model_norm="group", color_aug="od", rot90=True, sampler="patient_balanced", patches_per_patient=100, lr=1e-5),
}
if __name__ == "__main__":
    for e, c in EXPS.items():
        for s in (42, 43, 44, 45, 46):
            d = Path("configs/fast") / e; d.mkdir(parents=True, exist_ok=True)
            (d / f"split{s}.yaml").write_text(yaml.safe_dump({**c, "split_seed": s, "output_dir": f"runs/fast/{e}/split{s}"}, sort_keys=False))
    # site-grouped evaluation: runs/fast/site_folds.json = 5 groups of tissue-source sites (~94 patients each); test = one group, never seen in training
    import json
    folds = json.load(open("runs/fast/site_folds.json"))
    for e, c in (("site_base", EXPS["base"]), ("site_inst", EXPS["inst"]), ("site_base_s2", EXPS["base_s2"]), ("site_inst_s2", EXPS["inst_s2"])):
        d = Path("configs/fast") / e; d.mkdir(parents=True, exist_ok=True)
        for k, sites in enumerate(folds):
            (d / f"split{k}.yaml").write_text(yaml.safe_dump({**c, "split_seed": 42 + k, "site_holdout": sites, "output_dir": f"runs/fast/{e}/split{k}"}, sort_keys=False))
    print("wrote", len(EXPS) * 5, "configs")
