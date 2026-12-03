from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import streamlit as st
import torch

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
    st.image(uploaded_file, caption="Uploaded Chest X-Ray", use_container_width=True)

st.subheader("Grad-CAM Explainability")

if badge == "High Uncertainty":
    st.warning("Heatmap hidden due to High Uncertainty.")
elif uploaded_file is not None:
    try:
        src_path = str(BASE_DIR / "src")
        if src_path not in sys.path:
            sys.path.append(src_path)
        from explainability_iou import build_model

        model = build_model(num_classes=len(DISEASES), dropout_rate=0.2)
        model.eval()

        img_pil = Image.open(uploaded_file).convert("RGB")
        img_resized = img_pil.resize((224, 224))
        img_np = np.array(img_resized, dtype=np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor_img = (
            torch.from_numpy(((img_np - mean) / std).transpose(2, 0, 1))
            .unsqueeze(0)
            .float()
        )

        target_layers = [model.features[-1]]
        top_idx = int(np.argmax(probs)) if np.any(probs > 0) else 0

        with GradCAM(model=model, target_layers=target_layers) as cam:
            grayscale_cam = cam(
                input_tensor=tensor_img,
                targets=[ClassifierOutputTarget(top_idx)],
            )[0, :]

        heatmap_color = cv2.applyColorMap(
            np.uint8(255 * grayscale_cam),
            cv2.COLORMAP_JET,
        )
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB) / 255.0
        overlay = np.clip(0.6 * img_np + 0.4 * heatmap_rgb, 0.0, 1.0)

        st.image(
            (overlay * 255).astype(np.uint8),
            caption=f"Grad-CAM Overlay ({DISEASES[top_idx]})",
            use_container_width=True,
        )
    except Exception as exc:
        st.info(f"Grad-CAM overlay unavailable in this environment: {exc}")
else:
    st.info(f"Upload a Chest X-Ray image (PNG/JPG) to view Grad-CAM for {badge}.")
