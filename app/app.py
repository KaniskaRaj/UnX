from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="UnCXR", layout="wide")

st.title("UnCXR: Uncertainty-Aware Chest X-Ray Interface")
st.caption("Research prototype, not for clinical use.")

BASE_DIR = Path(__file__).resolve().parent.parent
DRIVE_DIR = Path("/content/drive/MyDrive/UnCXR_Dataset")

PREDS_DIR = (DRIVE_DIR / "preds") if (DRIVE_DIR / "preds").exists() else (BASE_DIR / "preds")
RESULTS_DIR = (DRIVE_DIR / "results") if (DRIVE_DIR / "results").exists() else (BASE_DIR / "results")

DISEASES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Pneumonia",
    "Pneumothorax",
]

# Compute Low/Medium/High cut-offs from validation uncertainty (terciles)
val_mc_path = PREDS_DIR / "mc_seed10_val.npy"
if val_mc_path.exists():
    val_mc = np.load(val_mc_path)
    val_unc_per_sample = np.mean(np.std(val_mc, axis=0), axis=1)
    low_cut, high_cut = np.percentile(val_unc_per_sample, [33.33, 66.67])
else:
    low_cut, high_cut = 0.09, 0.12

uploaded_file = st.file_uploader(
    "Upload a Chest X-Ray image (PNG/JPG)",
    type=["png", "jpg", "jpeg"],
)

test_mc_path = PREDS_DIR / "mc_seed10_test.npy"
if test_mc_path.exists():
    test_mc = np.load(test_mc_path)
    sample_idx = st.slider("Select Test Sample Index", 0, test_mc.shape[1] - 1, 0)
    probs = np.mean(test_mc[:, sample_idx, :], axis=0)
    unc_score = float(np.mean(np.std(test_mc[:, sample_idx, :], axis=0)))
else:
    st.info("No test MC array found at preds/mc_seed10_test.npy yet.")
    probs = np.zeros(len(DISEASES), dtype=np.float32)
    unc_score = 0.0

if unc_score < low_cut:
    badge = "Low Uncertainty"
elif unc_score < high_cut:
    badge = "Medium Uncertainty"
else:
    badge = "High Uncertainty"

col1, col2 = st.columns(2)
with col1:
    st.metric("Uncertainty Badge", badge)
with col2:
    st.metric("Uncertainty Score", f"{unc_score:.4f}")

prob_df = pd.DataFrame({
    "Disease": DISEASES,
    "Probability": np.round(probs, 4),
})
st.dataframe(prob_df, use_container_width=True)

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Chest X-Ray", width="stretch")

heatmap_path = RESULTS_DIR / "good_vs_bad_heatmaps.png"
if badge == "High Uncertainty":
    st.warning("Heatmap hidden due to High Uncertainty.")
elif heatmap_path.exists():
    st.image(str(heatmap_path), caption="Grad-CAM Localization Reference", width="stretch")
