# UnCXR: Uncertainty-Aware Chest X-Ray Classification, Explainability & Benchmark

> Research prototype, not for clinical use.

## Project Overview
UnCXR evaluates uncertainty estimation and localization reliability on chest X-ray disease classification across Temperature Scaling, MC Dropout, and 3-Seed Deep Ensembles, alongside out-of-distribution (OOD) shift analysis from NIH test (`test.csv`) to CheXpert (`chexpert_ood.csv`) and a Streamlit demo interface.

## Repository Structure
- `app/app.py` — Streamlit interface (`st.file_uploader`, `st.metric`, `st.image`, validation-based uncertainty badge cut-offs, heatmap hiding on High uncertainty, and clinical research disclaimer).
- `src/benchmark_uncxr.py` — Benchmark script computing error-detection AUPRC, Spearman correlation between uncertainty and `1 - IoU`, coverage sweep (`100%` down to `50%`) with bootstrap confidence intervals, and NIH vs. CheXpert OOD shift (`ks_2samp` and AUROC comparison).
- `preds/` and `results/` (or `/content/drive/MyDrive/UnCXR_Dataset/`) — Prediction arrays, `iou_table.csv`, generated CSVs (`method_ranking.csv`, `coverage_sweep_iou.csv`, `chexpert_shift.csv`), and plots (`coverage_vs_iou.png`, `iou_distribution_per_disease.png`, `good_vs_bad_heatmaps.png`).

## Run Instructions

### 1. Run the Benchmark Script
```bash
python src/benchmark_uncxr.py
```

### 2. Run the Streamlit App
```bash
streamlit run app/app.py
```

## Key Benchmark Summary
- **Method Ranking (by Error-Detection AUPRC):** Temperature Scaling (`0.4818`, Spearman `0.3404`, IoU gain at 80% coverage `+0.0225`) ranked ahead of MC Dropout (`0.4415`, Spearman `0.2411`, gain `+0.0073`) and Deep Ensemble (`0.3945`, Spearman `0.1856`, gain `+0.0016`) on the evaluated splits.
- **NIH vs. CheXpert Shift:** Evaluated across overlapping diseases (`Atelectasis`, `Cardiomegaly`, `Effusion`, `Pneumothorax`) using AUROC comparison and two-sample Kolmogorov-Smirnov (`ks_2samp`) tests on uncertainty distributions.
