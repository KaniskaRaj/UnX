import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, ks_2samp
from sklearn.metrics import roc_auc_score, average_precision_score

BASE_DIR = Path(__file__).resolve().parent.parent
DRIVE_DIR = Path("/content/drive/MyDrive/UnCXR_Dataset")

DATA_DIR = DRIVE_DIR if DRIVE_DIR.exists() else BASE_DIR
PREDS_DIR = DATA_DIR / "preds"
RESULTS_DIR = DATA_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DISEASES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Pneumonia",
    "Pneumothorax",
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def bootstrap_mean_ci(vals, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals)
    boots = [np.mean(rng.choice(vals, size=len(vals), replace=True)) for _ in range(n_boot)]
    return float(np.mean(vals)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    test_path = DATA_DIR / "processed" / "test.csv"
    if not test_path.exists():
        test_path = DATA_DIR / "data" / "test.csv"
    test_df = pd.read_csv(test_path)

    # 1. Deep Ensemble (3 seeds)
    s10 = np.load(PREDS_DIR / "test_seed10_logits.npy")
    s20 = np.load(PREDS_DIR / "test_seed20_logits.npy")
    s30 = np.load(PREDS_DIR / "test_seed30_logits.npy")
    assert len(test_df) == s10.shape[0] == s20.shape[0] == s30.shape[0], "Test row mismatch!"

    ens_stack = np.stack([sigmoid(s10), sigmoid(s20), sigmoid(s30)], axis=0)
    ens_probs = np.mean(ens_stack, axis=0)
    ens_unc = np.std(ens_stack, axis=0)

    # 2. MC Dropout
    mc_draws = np.load(PREDS_DIR / "mc_seed10_test.npy")
    mc_probs = np.mean(mc_draws, axis=0)
    mc_unc = np.std(mc_draws, axis=0)

    # 3. Temperature Scaling
    ts_probs = np.load(PREDS_DIR / "ts_seed10_test_probs.npy")
    ts_unc = 1.0 - np.maximum(ts_probs, 1.0 - ts_probs)

    row_lookup = {img: idx for idx, img in enumerate(test_df["Image Index"])}
    iou_df = pd.read_csv(PREDS_DIR / "iou_table.csv")
    assert iou_df["image_id"].isin(row_lookup).all(), "Unmatched image_id in IoU table!"

    methods = {
        "Deep Ensemble": (ens_probs, ens_unc),
        "MC Dropout": (mc_probs, mc_unc),
        "Temperature Scaling": (ts_probs, ts_unc),
    }

    y_true = test_df[DISEASES].values
    coverages = np.linspace(1.0, 0.5, 11)
    ranking_rows = []
    sweep_records = []

    for m_name, (probs, unc) in methods.items():
        pred_bin = (probs >= 0.5).astype(int)
        is_error = (pred_bin != y_true).astype(int).ravel()
        auprc_err = average_precision_score(is_error, unc.ravel())

        unc_box, one_minus_iou, ious_box = [], [], []
        for _, r in iou_df.iterrows():
            if r["disease"] in DISEASES:
                r_idx = row_lookup[r["image_id"]]
                d_idx = DISEASES.index(r["disease"])
                unc_box.append(unc[r_idx, d_idx])
                ious_box.append(r["iou"])
                one_minus_iou.append(1.0 - r["iou"])

        unc_box = np.array(unc_box)
        ious_box = np.array(ious_box)
        rho, _ = spearmanr(unc_box, np.array(one_minus_iou))

        order = np.argsort(unc_box)
        ious_sorted = ious_box[order]
        iou_100 = float(np.mean(ious_sorted))
        iou_80 = float(np.mean(ious_sorted[: int(np.floor(0.80 * len(ious_sorted)))]))
        iou_gain_80 = iou_80 - iou_100

        for cov in coverages:
            k = max(1, int(np.floor(cov * len(ious_sorted))))
            mean_i, lo_i, hi_i = bootstrap_mean_ci(ious_sorted[:k])
            sweep_records.append({
                "Method": m_name,
                "Coverage": round(float(cov * 100), 1),
                "Mean_IoU": mean_i,
                "CI_Low": lo_i,
                "CI_High": hi_i,
            })

        ranking_rows.append({
            "Method": m_name,
            "Error_Detection_AUPRC": round(float(auprc_err), 4),
            "Spearman_Unc_vs_1mIoU": round(float(rho), 4),
            "Mean_IoU_100pct": round(iou_100, 4),
            "Mean_IoU_80pct": round(iou_80, 4),
            "IoU_Gain_at_80pct": round(float(iou_gain_80), 4),
        })

    ranking_df = pd.DataFrame(ranking_rows).sort_values(by="Error_Detection_AUPRC", ascending=False)
    sweep_df = pd.DataFrame(sweep_records)
    ranking_df.to_csv(RESULTS_DIR / "method_ranking.csv", index=False)
    sweep_df.to_csv(RESULTS_DIR / "coverage_sweep_iou.csv", index=False)

    # Coverage vs IoU plot
    plt.figure(figsize=(8, 5))
    for method_name, grp in sweep_df.groupby("Method"):
        grp = grp.sort_values("Coverage", ascending=False)
        plt.plot(grp["Coverage"], grp["Mean_IoU"], marker="o", label=method_name)
        plt.fill_between(grp["Coverage"], grp["CI_Low"], grp["CI_High"], alpha=0.15)
    plt.gca().invert_xaxis()
    plt.title("Coverage vs. Mean Grad-CAM IoU (with 95% Bootstrap CI)")
    plt.xlabel("Coverage (%) - Lowest Uncertainty Cases Retained")
    plt.ylabel("Mean IoU (Boxed Test Set, n=697)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(RESULTS_DIR / "coverage_vs_iou.png", dpi=300, bbox_inches="tight")
    plt.close()

    # NIH vs CheXpert shift
    chex_path = DATA_DIR / "chexpert_ood.csv"
    if not chex_path.exists():
        chex_path = DATA_DIR / "data" / "chexpert_ood.csv"
    chex_df = pd.read_csv(chex_path)
    chex_mc = np.load(PREDS_DIR / "mc_seed10_chexpert.npy")
    assert len(chex_df) == chex_mc.shape[1], "CheXpert row mismatch!"
    chex_probs = np.mean(chex_mc, axis=0)
    chex_unc = np.std(chex_mc, axis=0)

    common_diseases = [d for d in DISEASES if d in test_df.columns and d in chex_df.columns]
    shift_rows = []
    for d in common_diseases:
        i = DISEASES.index(d)
        y_nih = test_df[d].values
        y_chex = chex_df[d].values
        auroc_nih = roc_auc_score(y_nih, mc_probs[:, i]) if len(np.unique(y_nih)) > 1 else np.nan
        auroc_chex = roc_auc_score(y_chex, chex_probs[:, i]) if len(np.unique(y_chex)) > 1 else np.nan
        ks_stat, ks_pval = ks_2samp(mc_unc[:, i], chex_unc[:, i])
        shift_rows.append({
            "Disease": d,
            "NIH_AUROC": round(float(auroc_nih), 4),
            "CheXpert_AUROC": round(float(auroc_chex), 4),
            "AUROC_Drop": round(float(auroc_nih - auroc_chex), 4),
            "NIH_Mean_Unc": round(float(np.mean(mc_unc[:, i])), 4),
            "CheXpert_Mean_Unc": round(float(np.mean(chex_unc[:, i])), 4),
            "KS_Stat": round(float(ks_stat), 4),
            "KS_pvalue": f"{ks_pval:.2e}",
        })
    pd.DataFrame(shift_rows).to_csv(RESULTS_DIR / "chexpert_shift.csv", index=False)
    print("All benchmark artifacts generated successfully in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
