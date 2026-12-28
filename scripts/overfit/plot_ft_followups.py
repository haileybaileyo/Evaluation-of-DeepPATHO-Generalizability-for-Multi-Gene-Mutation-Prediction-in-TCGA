"""Step 3 + 4: ft3 q2 baseline vs batch 256 (accum 4) vs head weight decay 10 vs Inception v3. Seed 42, same patients/patches. Train and validation overlaid; validation AUC below."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TR, VA, GR = "#2a78d6", "#eb6834", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "lines.linewidth": 2})
runs = [("UNI2-h, batch 64 (baseline q2)", "runs/ft3/q2_cosine_3e-6"), ("UNI2-h, batch 256", "runs/overfit/ft/q4_batch256"), ("UNI2-h, head weight decay 10", "runs/overfit/ft/q5_headwd10"), ("Inception v3, lr 1e-4", "runs/overfit/inception_cosine_1e-4")]
fig, ax = plt.subplots(2, 4, figsize=(17, 6.6), sharey="row", sharex="col")
for j, (n, p) in enumerate(runs):
    d = pd.read_csv(p + "/loss_curve.csv"); x = d.epoch
    ax[0, j].plot(x, d.train_loss, color=TR, marker="o", ms=3, label="train loss"); ax[0, j].plot(x, d.val_loss, color=VA, marker="o", ms=3, label="validation loss")
    if "val_loss_calibrated" in d: ax[0, j].plot(x, d.val_loss_calibrated, color=GR, ls="--", label="validation loss after rescaling (diagnostic)")
    ax[1, j].plot(x, d.val_patch_auc, color=VA, marker="o", ms=3, label="patch AUC"); ax[1, j].plot(x, d.val_patient_auc, color=GR, ls="--", marker="o", ms=3, label="patient AUC (mean patch prob.)")
    ax[0, j].set_title(n, fontsize=10); ax[1, j].set_xlabel("epoch")
ax[0, 0].set_ylabel("loss (class-weighted BCE)"); ax[1, 0].set_ylabel("validation AUC"); ax[0, 1].legend(frameon=False, fontsize=8.5); ax[1, 0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Full fine-tuning follow-ups, patch level, seed 42 (rescaled loss was not recorded for the baseline)", fontsize=11); fig.tight_layout(); fig.savefig("reports/overfit/curves_ft_followups.png", dpi=150); print("ok")
