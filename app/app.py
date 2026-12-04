from pathlib import Path
import sys
import urllib.request

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import streamlit as st
import torch

# ==========================================
# 1. PAGE CONFIG & CUSTOM ANIMATED CSS
# ==========================================
st.set_page_config(
    page_title="UnCXR | Uncertainty-Aware Radiology AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"] {
        scroll-behavior: smooth;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    @keyframes fadeSlideUp {
        0% { opacity: 0; transform: translateY(18px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseGlowGreen {
        0% { box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.45); }
        70% { box-shadow: 0 0 0 10px rgba(34, 197, 94, 0); }
        100% { box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }
    }

    @keyframes pulseGlowAmber {
        0% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.45); }
        70% { box-shadow: 0 0 0 10px rgba(245, 158, 11, 0); }
        100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0); }
    }

    @keyframes pulseGlowRed {
        0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.5); }
        70% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
        100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }

    @keyframes fillBar {
        from { width: 0%; }
    }

    .reveal-1 { animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
    .reveal-2 { animation: fadeSlideUp 0.65s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
    .reveal-3 { animation: fadeSlideUp 0.85s cubic-bezier(0.16, 1, 0.3, 1) forwards; }

    .hero-box {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.72));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(10px);
    }

    .nav-pills {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 1.25rem;
    }
    .nav-pill {
        text-decoration: none !important;
        color: #cbd5e1 !important;
        background: #0f172a;
        border: 1px solid #1e293b;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
        transition: all 0.22s ease;
    }
    .nav-pill:hover {
        border-color: #38bdf8;
        color: #38bdf8 !important;
        transform: translateY(-2px);
    }

    .glass-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    }
    .glass-card:hover {
        transform: translateY(-4px);
        border-color: rgba(56, 189, 248, 0.45);
        box-shadow: 0 12px 28px -8px rgba(0, 0, 0, 0.55);
    }

    .triage-banner {
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 1rem 1.3rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        border: 1px solid;
    }
    .triage-low {
        background: rgba(20, 83, 45, 0.35);
        border-color: rgba(34, 197, 94, 0.45);
        color: #dcfce7;
    }
    .triage-med {
        background: rgba(120, 53, 15, 0.38);
        border-color: rgba(245, 158, 11, 0.5);
        color: #fef3c7;
    }
    .triage-high {
        background: rgba(127, 29, 29, 0.38);
        border-color: rgba(239, 68, 68, 0.5);
        color: #fee2e2;
    }
    .pulse-dot {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .dot-green {
        background: #22c55e;
        animation: pulseGlowGreen 2s infinite;
    }
    .dot-amber {
        background: #f59e0b;
        animation: pulseGlowAmber 1.8s infinite;
    }
    .dot-red {
        background: #ef4444;
        animation: pulseGlowRed 1.6s infinite;
    }

    .prob-row { margin-bottom: 0.72rem; }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        margin-bottom: 4px;
    }
    .prob-track {
        width: 100%;
        height: 8px;
        background: #1e293b;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        animation: fillBar 0.9s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. PATHS, CONSTANTS & MODEL LOADING
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
DRIVE_DIR = Path("/content/drive/MyDrive/UnCXR_Dataset")
CKPT_DIR = BASE_DIR / "checkpoints"

PREDS_DIR = (DRIVE_DIR / "preds") if (DRIVE_DIR / "preds").exists() else (BASE_DIR / "preds")
RESULTS_DIR = (DRIVE_DIR / "results") if (DRIVE_DIR / "results").exists() else (BASE_DIR / "results")

RELEASE_URLS = {
    10: "https://github.com/KaniskaRaj/UnX/releases/download/v1.0-ensemble/seed10.pt",
    30: "https://github.com/KaniskaRaj/UnX/releases/download/v1.0-ensemble/seed30.pt",
}

DISEASES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Pneumonia",
    "Pneumothorax",
]


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


@st.cache_resource
def load_ensemble_models():
    src_path = str(BASE_DIR / "src")
    if src_path not in sys.path:
        sys.path.append(src_path)
    from explainability_iou import build_model

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    models_by_seed = {}
    status = {}

    for seed, url in RELEASE_URLS.items():
        ckpt_path = CKPT_DIR / f"seed{seed}.pt"
        downloaded_or_present = ckpt_path.exists()
        if not downloaded_or_present:
            try:
                urllib.request.urlretrieve(url, ckpt_path)
                downloaded_or_present = ckpt_path.exists()
            except Exception as exc:
                status[seed] = f"download failed: {exc}"

        model = build_model(num_classes=len(DISEASES), dropout_rate=0.2)
        if downloaded_or_present:
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                raw_state = _extract_state_dict(ckpt)
                cleaned = {k.replace("module.", ""): v for k, v in raw_state.items()}
                model.load_state_dict(cleaned, strict=False)
                status[seed] = "loaded"
            except Exception as exc:
                status[seed] = f"load failed: {exc}"
        else:
            status.setdefault(seed, "missing checkpoint")

        model.eval()
        models_by_seed[seed] = model

    return models_by_seed, status


def preprocess_xray(pil_img: Image.Image):
    img_resized = pil_img.convert("RGB").resize((224, 224))
    img_np = np.array(img_resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor_img = (
        torch.from_numpy(((img_np - mean) / std).transpose(2, 0, 1))
        .unsqueeze(0)
        .float()
    )
    return img_np, tensor_img


@st.cache_data
def get_uncertainty_cutoffs():
    val_mc_path = PREDS_DIR / "mc_seed10_val.npy"
    if val_mc_path.exists():
        val_mc = np.load(val_mc_path)
        val_unc_per_sample = np.mean(np.std(val_mc, axis=0), axis=1)
        return tuple(np.percentile(val_unc_per_sample, [33.33, 66.67]))
    return 0.09, 0.12


@st.cache_data
def load_test_mc():
    test_mc_path = PREDS_DIR / "mc_seed10_test.npy"
    if test_mc_path.exists():
        return np.load(test_mc_path)
    return None


def get_badge_style(unc_score: float, low_cut: float, high_cut: float):
    if unc_score < low_cut:
        return (
            "Low Uncertainty",
            "triage-low",
            "dot-green",
            "LOW UNCERTAINTY — High Localization Reliability",
        )
    elif unc_score < high_cut:
        return (
            "Medium Uncertainty",
            "triage-med",
            "dot-amber",
            "MEDIUM UNCERTAINTY — Interpret Localization with Caution",
        )
    else:
        return (
            "High Uncertainty",
            "triage-high",
            "dot-red",
            "HIGH UNCERTAINTY — Abstain & Defer to Radiologist",
        )


def render_probability_bars(probs: np.ndarray):
    paired = sorted(zip(DISEASES, probs), key=lambda x: x[1], reverse=True)
    bars_html = ""
    for idx, (disease, p) in enumerate(paired):
        pct = min(max(float(p) * 100.0, 1.5), 100.0)
        bar_color = "#38bdf8" if idx == 0 else ("#818cf8" if p >= 0.25 else "#475569")
        weight = "700" if idx == 0 else "500"
        bars_html += f"""
        <div class="prob-row">
            <div class="prob-header">
                <span style="font-weight:{weight}; color:#f1f5f9;">{disease}</span>
                <span style="font-family:monospace; color:#cbd5e1;">{float(p):.4f}</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill" style="width:{pct:.1f}%; background:{bar_color};"></div>
            </div>
        </div>
        """
    st.markdown(bars_html, unsafe_allow_html=True)


low_cut, high_cut = get_uncertainty_cutoffs()
models_by_seed, ckpt_status = load_ensemble_models()

# ==========================================
# 3. HERO HEADER & SIDEBAR CONTROLS
# ==========================================
st.markdown(
    """
    <div class="hero-box reveal-1">
        <span style="background:#0284c7; color:white; padding:3px 10px; border-radius:999px; font-size:0.72rem; font-weight:700; letter-spacing:0.06em;">
            UNCERTAINTY-AWARE RADIOLOGY AI
        </span>
        <h2 style="margin:6px 0 2px 0;">UnCXR: Uncertainty-Aware Chest X-Ray Interface</h2>
        <div style="color:#94a3b8; font-size:0.9rem;">
            Multi-Seed DenseNet-121 Ensemble • Epistemic Uncertainty Gating • Grad-CAM Explainability
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🫁 UnCXR Workbench")
    st.caption("DenseNet-121 Ensemble (Seeds 10 & 30)")
    st.divider()

    cam_seed = st.selectbox("Grad-CAM Checkpoint Seed", [10, 30], index=0)
    target_choice = st.selectbox(
        "Grad-CAM Target Pathology",
        ["Auto (Top Prediction)"] + DISEASES,
        index=0,
    )
    force_cam = st.checkbox(
        "Override High-Uncertainty Heatmap Gate",
        value=False,
        help="By default, Grad-CAM is hidden when uncertainty reaches the High tercile.",
    )
    st.divider()
    with st.expander("Model & Threshold Status", expanded=False):
        st.write(f"**Seed 10:** `{ckpt_status.get(10, 'unknown')}`")
        st.write(f"**Seed 30:** `{ckpt_status.get(30, 'unknown')}`")
        st.write(f"**Low / Med Cut:** `{low_cut:.4f}`")
        st.write(f"**Med / High Cut:** `{high_cut:.4f}`")
    st.warning("⚠️ **Research prototype, not for clinical use.**")

# ==========================================
# 4. EXPLICIT INPUT MODE SELECTOR (NO AUTO-RUN)
# ==========================================
input_mode = st.radio(
    "Select Input Mode",
    ["Upload Chest X-Ray (Live Inference)", "Browse Pre-Computed Test Set"],
    horizontal=True,
)

if input_mode == "Upload Chest X-Ray (Live Inference)":
    uploaded_file = st.file_uploader(
        "Upload a Chest X-Ray image (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is None:
        st.markdown(
            """
            <div class="glass-card reveal-2" style="text-align:center; padding:2.5rem 1.5rem; margin-top:0.8rem;">
                <div style="font-size:2.2rem; margin-bottom:0.5rem;">🩻</div>
                <h4 style="margin-bottom:0.4rem;">Ready for Chest X-Ray Inference</h4>
                <p style="color:#94a3b8; max-width:540px; margin:0 auto;">
                    Upload a PNG or JPG chest radiograph above to run multi-seed DenseNet-121 inference,
                    epistemic uncertainty triage, and Grad-CAM spatial localization.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        with st.status("Running multi-seed ensemble & Grad-CAM...", expanded=False) as status:
            img_pil = Image.open(uploaded_file).convert("RGB")
            img_np, tensor_img = preprocess_xray(img_pil)

            seed_probs = []
            with torch.no_grad():
                for seed in (10, 30):
                    logits = models_by_seed[seed](tensor_img)
                    seed_probs.append(torch.sigmoid(logits).squeeze(0).cpu().numpy())

            probs_2x7 = np.stack(seed_probs, axis=0)
            probs = np.mean(probs_2x7, axis=0)
            unc_score = float(np.mean(np.std(probs_2x7, axis=0)))
            status.update(label="Inference complete", state="complete")

        # Smooth-scroll anchor navigation pills
        st.markdown(
            """
            <div class="nav-pills reveal-1">
                <a class="nav-pill" href="#triage-section">1. Uncertainty Triage</a>
                <a class="nav-pill" href="#imaging-section">2. Radiograph & Grad-CAM</a>
                <a class="nav-pill" href="#probabilities-section">3. Disease Probabilities</a>
                <a class="nav-pill" href="#benchmark-section">4. Validation Context</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # --- SECTION 1: PULSING TRIAGE BANNER & KPI CARDS ---
        st.markdown('<div id="triage-section"></div>', unsafe_allow_html=True)
        badge, banner_cls, dot_cls, title_msg = get_badge_style(unc_score, low_cut, high_cut)
        top_idx = int(np.argmax(probs)) if np.any(probs > 0) else 0
        active_idx = top_idx if target_choice == "Auto (Top Prediction)" else DISEASES.index(target_choice)

        st.markdown(
            f"""
            <div class="triage-banner {banner_cls} reveal-1">
                <div class="pulse-dot {dot_cls}"></div>
                <div>
                    <div style="font-weight:700; font-size:1.02rem;">{title_msg}</div>
                    <div style="font-size:0.86rem; opacity:0.9;">
                        Uncertainty Score: <b>{unc_score:.4f}</b> &nbsp;•&nbsp;
                        Validation Terciles: Low &lt; <b>{low_cut:.4f}</b> &lt; Medium &lt; <b>{high_cut:.4f}</b> &lt; High
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown(
                f"""
                <div class="glass-card reveal-1">
                    <div style="color:#94a3b8; font-size:0.78rem; text-transform:uppercase;">Top Predicted Finding</div>
                    <div style="font-size:1.55rem; font-weight:700; color:#38bdf8; margin:4px 0;">{DISEASES[top_idx]}</div>
                    <div style="font-size:0.85rem; color:#cbd5e1;">Ensemble Probability: <b>{probs[top_idx]*100:.2f}%</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="glass-card reveal-2">
                    <div style="color:#94a3b8; font-size:0.78rem; text-transform:uppercase;">Epistemic Uncertainty</div>
                    <div style="font-size:1.55rem; font-weight:700; color:#f8fafc; margin:4px 0;">{unc_score:.4f}</div>
                    <div style="font-size:0.85rem; color:#cbd5e1;">Triage Tier: <b>{badge}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="glass-card reveal-3">
                    <div style="color:#94a3b8; font-size:0.78rem; text-transform:uppercase;">Grad-CAM Target</div>
                    <div style="font-size:1.55rem; font-weight:700; color:#a78bfa; margin:4px 0;">{DISEASES[active_idx]}</div>
                    <div style="font-size:0.85rem; color:#cbd5e1;">Checkpoint: <b>Seed {cam_seed}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")

        # --- SECTION 2 & 3: SIDE-BY-SIDE SCANS + ANIMATED PROBABILITY BARS ---
        st.markdown('<div id="imaging-section"></div>', unsafe_allow_html=True)
        col_scan, col_cam, col_probs = st.columns([1.05, 1.05, 1.15], gap="medium")

        with col_scan:
            st.markdown('<div class="glass-card reveal-2">', unsafe_allow_html=True)
            st.markdown("#### Uploaded Chest X-Ray")
            st.image(img_pil, caption=f"Input: {uploaded_file.name}", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_cam:
            st.markdown('<div class="glass-card reveal-2">', unsafe_allow_html=True)
            st.markdown("#### Grad-CAM Explainability")
            if badge == "High Uncertainty" and not force_cam:
                st.warning("Heatmap hidden due to High Uncertainty.")
            else:
                try:
                    cam_model = models_by_seed[cam_seed]
                    target_layers = [cam_model.features[-1]]

                    with GradCAM(model=cam_model, target_layers=target_layers) as cam:
                        grayscale_cam = cam(
                            input_tensor=tensor_img,
                            targets=[ClassifierOutputTarget(active_idx)],
                        )[0, :]

                    heatmap_color = cv2.applyColorMap(
                        np.uint8(255 * grayscale_cam),
                        cv2.COLORMAP_JET,
                    )
                    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB) / 255.0
                    overlay = np.clip(0.6 * img_np + 0.4 * heatmap_rgb, 0.0, 1.0)

                    st.image(
                        (overlay * 255).astype(np.uint8),
                        caption=f"Grad-CAM Overlay ({DISEASES[active_idx]} | Seed {cam_seed})",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.info(f"Grad-CAM overlay unavailable in this environment: {exc}")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_probs:
            st.markdown('<div id="probabilities-section"></div>', unsafe_allow_html=True)
            st.markdown('<div class="glass-card reveal-3">', unsafe_allow_html=True)
            st.markdown("#### Pathology Probabilities")
            render_probability_bars(probs)
            st.markdown("</div>", unsafe_allow_html=True)

else:
    # --- EXPLICIT PRE-COMPUTED TEST SET BROWSER ---
    test_mc = load_test_mc()
    if test_mc is None:
        st.info("No test MC array found at preds/mc_seed10_test.npy yet.")
    else:
        sample_idx = st.slider("Select Test Sample Index", 0, test_mc.shape[1] - 1, 0)
        probs = np.mean(test_mc[:, sample_idx, :], axis=0)
        unc_score = float(np.mean(np.std(test_mc[:, sample_idx, :], axis=0)))
        badge, banner_cls, dot_cls, title_msg = get_badge_style(unc_score, low_cut, high_cut)

        st.markdown(
            f"""
            <div class="triage-banner {banner_cls} reveal-1">
                <div class="pulse-dot {dot_cls}"></div>
                <div>
                    <div style="font-weight:700; font-size:1.02rem;">{title_msg} (Test Index #{sample_idx})</div>
                    <div style="font-size:0.86rem; opacity:0.9;">
                        MC Dropout Uncertainty Score: <b>{unc_score:.4f}</b> &nbsp;•&nbsp;
                        Cut-offs: Low &lt; <b>{low_cut:.4f}</b> &lt; Medium &lt; <b>{high_cut:.4f}</b>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="glass-card reveal-2">', unsafe_allow_html=True)
        st.markdown(f"#### Pre-Computed MC Probabilities (Sample #{sample_idx})")
        render_probability_bars(probs)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption(
            f"Switch to 'Upload Chest X-Ray (Live Inference)' above to run live Grad-CAM overlays."
        )

# ==========================================
# 5. STUDY BENCHMARK CONTEXT EXPANDER
# ==========================================
st.write("")
st.markdown('<div id="benchmark-section"></div>', unsafe_allow_html=True)
with st.expander("📊 Study Calibration & Selective Localization Context (NIH ChestX-ray14 & CheXpert OOD)", expanded=False):
    b1, b2, b3 = st.columns(3)
    b1.metric("Mean Grad-CAM IoU (100% Coverage)", "0.2404", "Baseline n = 697 boxed scans")
    b2.metric("Mean Grad-CAM IoU (80% Coverage)", "0.2629", "+0.0225 gain via uncertainty gating")
    b3.metric("Top Error-Detection Method", "Temp. Scaling", "AUPRC 0.4818 | Spearman ρ = 0.3404")
