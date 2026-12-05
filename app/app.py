from pathlib import Path
import sys
import urllib.request

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import streamlit as st
import torch
import torch.nn as nn

# ==========================================
# 1. PAGE CONFIG & THEME-ADAPTIVE CSS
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
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    @keyframes fadeSlideUp {
        0% { opacity: 0; transform: translateY(14px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseGlowGreen {
        0% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.45); }
        70% { box-shadow: 0 0 0 9px rgba(22, 163, 74, 0); }
        100% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0); }
    }

    @keyframes pulseGlowAmber {
        0% { box-shadow: 0 0 0 0 rgba(217, 119, 6, 0.45); }
        70% { box-shadow: 0 0 0 9px rgba(217, 119, 6, 0); }
        100% { box-shadow: 0 0 0 0 rgba(217, 119, 6, 0); }
    }

    @keyframes pulseGlowRed {
        0% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.45); }
        70% { box-shadow: 0 0 0 9px rgba(220, 38, 38, 0); }
        100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0); }
    }

    @keyframes fillBar {
        from { width: 0%; }
    }

    .reveal-1 { animation: fadeSlideUp 0.4s ease-out forwards; }
    .reveal-2 { animation: fadeSlideUp 0.6s ease-out forwards; }
    .reveal-3 { animation: fadeSlideUp 0.8s ease-out forwards; }

    /* High-Contrast Clinical Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        border-radius: 14px;
        padding: 1.45rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px -6px rgba(15, 23, 42, 0.25);
    }
    .hero-box h2 {
        color: #ffffff !important;
        margin: 8px 0 4px 0 !important;
        font-size: 1.65rem !important;
        font-weight: 700 !important;
    }
    .hero-box p {
        color: #cbd5e1 !important;
        margin: 0 !important;
        font-size: 0.92rem !important;
    }

    /* Quick-Scroll Pills */
    .nav-pills {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        margin-bottom: 1.2rem;
    }
    .nav-pill {
        text-decoration: none !important;
        color: var(--text-color) !important;
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .nav-pill:hover {
        border-color: #0284c7;
        color: #0284c7 !important;
        transform: translateY(-2px);
    }

    /* Theme-Adaptive Cards */
    .glass-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        color: var(--text-color);
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
    }
    .glass-card:hover {
        transform: translateY(-3px);
        border-color: #0284c7;
        box-shadow: 0 10px 22px -8px rgba(0, 0, 0, 0.14);
    }

    /* Method Breakdown Cards */
    .method-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-top: 4px solid #0284c7;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        color: var(--text-color);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }
    .method-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 22px -8px rgba(0, 0, 0, 0.14);
    }
    .rank-pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }

    /* Triage Banners */
    .triage-banner {
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        border: 1px solid;
    }
    .triage-low {
        background: #ecfdf5;
        border-color: #6ee7b7;
        color: #065f46 !important;
    }
    .triage-med {
        background: #fffbeb;
        border-color: #fcd34d;
        color: #92400e !important;
    }
    .triage-high {
        background: #fef2f2;
        border-color: #fca5a5;
        color: #991b1b !important;
    }
    .pulse-dot {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .dot-green { background: #16a34a; animation: pulseGlowGreen 2s infinite; }
    .dot-amber { background: #d97706; animation: pulseGlowAmber 1.8s infinite; }
    .dot-red   { background: #dc2626; animation: pulseGlowRed 1.6s infinite; }

    /* Probability Bars */
    .prob-row { margin-bottom: 0.72rem; }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        margin-bottom: 4px;
        color: var(--text-color);
    }
    .prob-track {
        width: 100%;
        height: 8px;
        background: rgba(128, 128, 128, 0.22);
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        animation: fillBar 0.85s cubic-bezier(0.22, 1, 0.36, 1) forwards;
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

RELEASE_URLS = {
    10: "https://github.com/KaniskaRaj/UnX/releases/download/v1.0-ensemble/seed10.pt",
    20: "https://github.com/KaniskaRaj/UnX/releases/download/v1.0-ensemble/seed20.pt",
    30: "https://github.com/KaniskaRaj/UnX/releases/download/v1.0-ensemble/seed30.pt",
}

ENSEMBLE_SEEDS = (10, 20, 30)
PRIMARY_SEED = 10
TEMP_SCALAR = 1.1358  # Optimal Temperature Scaling parameter fitted on NIH validation split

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
def load_primary_platt_params():
    """Load per-class Platt scaling parameters (a, b) for primary Seed 10."""
    a_path = PREDS_DIR / f"platt_seed{PRIMARY_SEED}_a.npy"
    b_path = PREDS_DIR / f"platt_seed{PRIMARY_SEED}_b.npy"
    if a_path.exists() and b_path.exists():
        return np.load(a_path), np.load(b_path)
    return None


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _binary_entropy_pct(probs: np.ndarray) -> float:
    """Normalized binary Shannon entropy across 7 pathologies expressed as 0–100%."""
    eps = 1e-7
    p = np.clip(probs, eps, 1.0 - eps)
    ent = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    return float(np.mean(ent) * 100.0)


def _enable_dropout(model: nn.Module):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def run_all_uncertainty_methods(
    tensor_img: torch.Tensor,
    models_by_seed: dict,
    platt_ab,
    mc_passes: int = 20,
) -> dict:
    """
    Uses Seed 10 as the primary model for calibrated probabilities, Temperature Scaling,
    MC Dropout, and Grad-CAM, while using all 3 ensemble checkpoints (10, 20, 30)
    to compute Deep Ensemble epistemic disagreement.
    """
    primary_model = models_by_seed[PRIMARY_SEED]

    raw_logits_by_seed = {}
    with torch.no_grad():
        for seed in ENSEMBLE_SEEDS:
            models_by_seed[seed].eval()
            raw_logits_by_seed[seed] = models_by_seed[seed](tensor_img).squeeze(0).cpu().numpy()

    logits_primary = raw_logits_by_seed[PRIMARY_SEED]

    # Calibrated Disease Probabilities (Per-Class Platt on Seed 10 -> ~97% ECE reduction)
    if platt_ab is not None:
        a10, b10 = platt_ab
        cal_probs = _sigmoid_np(a10 * logits_primary + b10)
    else:
        cal_probs = _sigmoid_np(logits_primary / TEMP_SCALAR)

    # 1. Temperature Scaling Uncertainty (%) — Primary model (Rank #1 in benchmark)
    ts_probs = _sigmoid_np(logits_primary / TEMP_SCALAR)
    ts_unc_pct = _binary_entropy_pct(ts_probs)

    # 2. MC Dropout Uncertainty (%) — 20 Stochastic Forward Passes on primary model (Rank #2)
    primary_model.eval()
    _enable_dropout(primary_model)
    mc_samples = []
    with torch.no_grad():
        for _ in range(mc_passes):
            mc_logits = primary_model(tensor_img).squeeze(0).cpu().numpy()
            if platt_ab is not None:
                a10, b10 = platt_ab
                mc_samples.append(_sigmoid_np(a10 * mc_logits + b10))
            else:
                mc_samples.append(_sigmoid_np(mc_logits / TEMP_SCALAR))
    primary_model.eval()

    mc_stack = np.stack(mc_samples, axis=0)  # [20, 7]
    mc_std = float(np.mean(np.std(mc_stack, axis=0)))
    mc_unc_pct = min((mc_std / 0.25) * 100.0, 100.0)

    # 3. Deep Ensemble Uncertainty (%) — Cross-model disagreement across all 3 models (Rank #3)
    ens_stack = np.stack(
        [_sigmoid_np(raw_logits_by_seed[s] / TEMP_SCALAR) for s in ENSEMBLE_SEEDS],
        axis=0,
    )  # [3, 7]
    ens_std = float(np.mean(np.std(ens_stack, axis=0)))
    ens_unc_pct = min((ens_std / 0.25) * 100.0, 100.0)

    return {
        "cal_probs": cal_probs,
        "ts_unc_pct": ts_unc_pct,
        "mc_unc_pct": mc_unc_pct,
        "mc_raw_std": mc_std,
        "ens_unc_pct": ens_unc_pct,
        "ens_raw_std": ens_std,
    }


def generate_gradcam_overlay(
    cam_model,
    tensor_img: torch.Tensor,
    img_np: np.ndarray,
    target_idx: int,
    suppress_air: bool = True,
) -> np.ndarray:
    """Compute Grad-CAM on primary Seed 10 with optional air-background suppression."""
    cam_model.eval()
    target_layers = [cam_model.features[-1]]

    with GradCAM(model=cam_model, target_layers=target_layers) as cam:
        grayscale_cam = cam(
            input_tensor=tensor_img,
            targets=[ClassifierOutputTarget(target_idx)],
        )[0, :]

    if suppress_air:
        gray_img = np.mean(img_np, axis=2)
        body_mask = (gray_img > 0.05).astype(np.float32)
        body_mask = cv2.GaussianBlur(body_mask, (15, 15), 0)
        grayscale_cam = grayscale_cam * body_mask
        if grayscale_cam.max() > 0:
            grayscale_cam = grayscale_cam / grayscale_cam.max()

    heatmap_color = cv2.applyColorMap(np.uint8(255 * grayscale_cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.clip(0.60 * img_np + 0.40 * heatmap_rgb, 0.0, 1.0)
    return (overlay * 255).astype(np.uint8)


def classify_triage_tier(primary_unc_pct: float, low_cutoff_pct: float = 55.0, high_cutoff_pct: float = 75.0):
    if primary_unc_pct < low_cutoff_pct:
        return (
            "Low Uncertainty",
            "triage-low",
            "dot-green",
            "LOW UNCERTAINTY — High Localization Reliability (Retained in 80% Coverage)",
        )
    elif primary_unc_pct < high_cutoff_pct:
        return (
            "Medium Uncertainty",
            "triage-med",
            "dot-amber",
            "MEDIUM UNCERTAINTY — Interpret Localization with Clinical Caution",
        )
    else:
        return (
            "High Uncertainty",
            "triage-high",
            "dot-red",
            "HIGH UNCERTAINTY — Abstain & Defer to Radiologist (Top 20% Filtered)",
        )


def render_probability_bars(probs: np.ndarray):
    paired = sorted(zip(DISEASES, probs), key=lambda x: x[1], reverse=True)
    bars_html = ""
    for idx, (disease, p) in enumerate(paired):
        pct = min(max(float(p) * 100.0, 1.5), 100.0)
        bar_color = "#0284c7" if idx == 0 else ("#6366f1" if p >= 0.25 else "#64748b")
        weight = "700" if idx == 0 else "500"
        bars_html += f"""
        <div class="prob-row">
            <div class="prob-header">
                <span style="font-weight:{weight}; color:var(--text-color);">{disease}</span>
                <span style="font-family:monospace; color:var(--text-color);">{float(p)*100:.2f}%</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill" style="width:{pct:.1f}%; background:{bar_color};"></div>
            </div>
        </div>
        """
    st.markdown(bars_html, unsafe_allow_html=True)


models_by_seed, ckpt_status = load_ensemble_models()
platt_ab = load_primary_platt_params()

# ==========================================
# 3. HERO HEADER & SIDEBAR CONTROLS
# ==========================================
st.markdown(
    """
    <div class="hero-box reveal-1">
        <span style="background:#0284c7; color:#ffffff; padding:3px 10px; border-radius:999px; font-size:0.72rem; font-weight:700; letter-spacing:0.06em;">
            UNCERTAINTY-AWARE RADIOLOGY AI
        </span>
        <h2>UnCXR: Uncertainty-Aware Chest X-Ray Interface</h2>
        <p>Per-Class Platt Calibration • Multi-Method Uncertainty Quantification • Grad-CAM Explainability</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🫁 UnCXR Controls")
    st.caption("DenseNet-121 • NIH ChestX-ray14 & CheXpert OOD")
    st.divider()

    target_choice = st.selectbox(
        "Grad-CAM Target Pathology",
        ["Auto (Top Prediction)"] + DISEASES,
        index=0,
    )
    high_gate_pct = st.slider(
        "Abstention Gate Threshold (%)",
        min_value=40.0,
        max_value=95.0,
        value=75.0,
        step=2.5,
        help="Suppresses Grad-CAM heatmap when primary Temperature-Scaled uncertainty exceeds this cutoff.",
    )
    suppress_air = st.checkbox(
        "Suppress Outside-Body Air Background",
        value=True,
        help="Masks pure-black air margins outside the chest silhouette while preserving outer lung fields.",
    )
    compare_reversed = st.checkbox(
        "Compare with Horizontally Reversed X-Ray (Flip Audit)",
        value=False,
        help="Mirrors the radiograph left-to-right to evaluate anatomical lateralization, uncertainty shift, and Grad-CAM focus.",
    )
    force_cam = st.checkbox(
        "Override High-Uncertainty Heatmap Gate",
        value=False,
        help="Force-display Grad-CAM even when uncertainty exceeds the abstention gate.",
    )
    st.divider()
    with st.expander("Calibration & Model Status", expanded=False):
        loaded_count = sum(1 for s in ENSEMBLE_SEEDS if ckpt_status.get(s) == "loaded")
        st.write(f"**Primary Model:** `{ckpt_status.get(PRIMARY_SEED, 'unknown')}`")
        st.write(f"**Platt Calibration:** `{'Active' if platt_ab is not None else 'Temp Fallback'}`")
        st.write(f"**Deep Ensemble:** `{loaded_count}/{len(ENSEMBLE_SEEDS)} models active`")
        st.write("**MC Dropout Passes:** `20` (`p = 0.2`)")
    st.warning("⚠️ **Research prototype, not for clinical use.**")

# ==========================================
# 4. CHEST X-RAY UPLOAD & LIVE ANALYSIS
# ==========================================
uploaded_file = st.file_uploader(
    "Upload a Chest X-Ray image (PNG / JPG)",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is None:
    st.markdown(
        """
        <div class="glass-card reveal-2" style="text-align:center; padding:2.4rem 1.5rem; margin-top:0.6rem;">
            <div style="font-size:2.1rem; margin-bottom:0.4rem;">🩻</div>
            <div style="font-size:1.12rem; font-weight:700; margin-bottom:0.35rem;">Ready for Chest X-Ray Analysis</div>
            <div style="opacity:0.8; max-width:560px; margin:0 auto; font-size:0.9rem;">
                Upload a PNG or JPG chest radiograph above to compute Per-Class Platt calibrated disease
                probabilities, separate uncertainty percentages across Temperature Scaling, MC Dropout, and
                3-Model Deep Ensemble, and Grad-CAM spatial localization.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    with st.status("Running Platt calibration, 20-pass MC Dropout, 3-Model Deep Ensemble & Grad-CAM...", expanded=False) as status:
        img_pil = Image.open(uploaded_file).convert("RGB")
        img_np, tensor_img = preprocess_xray(img_pil)
        res = run_all_uncertainty_methods(
            tensor_img, models_by_seed, platt_ab, mc_passes=20
        )
        probs = res["cal_probs"]
        ts_pct = res["ts_unc_pct"]
        mc_pct = res["mc_unc_pct"]
        ens_pct = res["ens_unc_pct"]
        status.update(label="Analysis complete", state="complete")

    # Smooth-scroll anchor navigation pills
    st.markdown(
        """
        <div class="nav-pills reveal-1">
            <a class="nav-pill" href="#triage-section">1. Safety Triage</a>
            <a class="nav-pill" href="#uq-methods-section">2. Uncertainty Breakdown (3 Methods)</a>
            <a class="nav-pill" href="#imaging-section">3. Radiograph & Grad-CAM</a>
            <a class="nav-pill" href="#probabilities-section">4. Calibrated Probabilities</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- SECTION 1: SAFETY TRIAGE BANNER ---
    st.markdown('<div id="triage-section"></div>', unsafe_allow_html=True)
    badge, banner_cls, dot_cls, title_msg = classify_triage_tier(
        ts_pct, low_cutoff_pct=55.0, high_cutoff_pct=high_gate_pct
    )
    top_idx = int(np.argmax(probs)) if np.any(probs > 0) else 0
    active_idx = top_idx if target_choice == "Auto (Top Prediction)" else DISEASES.index(target_choice)

    st.markdown(
        f"""
        <div class="triage-banner {banner_cls} reveal-1">
            <div class="pulse-dot {dot_cls}"></div>
            <div>
                <div style="font-weight:700; font-size:1.02rem;">{title_msg}</div>
                <div style="font-size:0.86rem; opacity:0.92;">
                    Top Finding: <b>{DISEASES[top_idx]} ({probs[top_idx]*100:.2f}%)</b> &nbsp;•&nbsp;
                    Primary Gate Uncertainty (Temp. Scaling): <b>{ts_pct:.1f}%</b> &nbsp;•&nbsp;
                    Abstention Gate: <b>{high_gate_pct:.1f}%</b>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- SECTION 2: SEPARATE UNCERTAINTY PERCENTAGES (3 METHODS) ---
    st.markdown('<div id="uq-methods-section"></div>', unsafe_allow_html=True)
    st.markdown("#### Uncertainty Quantification Breakdown (%)")
    u1, u2, u3 = st.columns(3, gap="medium")

    with u1:
        st.markdown(
            f"""
            <div class="method-card reveal-1" style="border-top-color:#0284c7;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:0.78rem; font-weight:700; text-transform:uppercase; opacity:0.75;">Temperature Scaling</span>
                    <span class="rank-pill" style="background:#e0f2fe; color:#0369a1;">Rank #1 • AUPRC 0.4818</span>
                </div>
                <div style="font-size:2.05rem; font-weight:800; color:#0284c7; margin:6px 0 2px 0;">{ts_pct:.1f}%</div>
                <div style="font-size:0.82rem; opacity:0.82;">Calibrated Predictive Entropy (T = {TEMP_SCALAR})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with u2:
        st.markdown(
            f"""
            <div class="method-card reveal-2" style="border-top-color:#7c3aed;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:0.78rem; font-weight:700; text-transform:uppercase; opacity:0.75;">MC Dropout (20 Passes)</span>
                    <span class="rank-pill" style="background:#ede9fe; color:#5b21b6;">Rank #2 • AUPRC 0.4415</span>
                </div>
                <div style="font-size:2.05rem; font-weight:800; color:#7c3aed; margin:6px 0 2px 0;">{mc_pct:.1f}%</div>
                <div style="font-size:0.82rem; opacity:0.82;">Stochastic Epistemic Std: <code>{res['mc_raw_std']:.4f}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with u3:
        st.markdown(
            f"""
            <div class="method-card reveal-3" style="border-top-color:#0d9488;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:0.78rem; font-weight:700; text-transform:uppercase; opacity:0.75;">Deep Ensemble (3 Models)</span>
                    <span class="rank-pill" style="background:#ccfbf1; color:#115e59;">Rank #3 • AUPRC 0.3945</span>
                </div>
                <div style="font-size:2.05rem; font-weight:800; color:#0d9488; margin:6px 0 2px 0;">{ens_pct:.1f}%</div>
                <div style="font-size:0.82rem; opacity:0.82;">Ensemble Epistemic Std: <code>{res['ens_raw_std']:.4f}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # --- SECTION 3 & 4: SIDE-BY-SIDE SCANS + CALIBRATED PROBABILITY BARS ---
    st.markdown('<div id="imaging-section"></div>', unsafe_allow_html=True)
    col_scan, col_cam, col_probs = st.columns([1.05, 1.05, 1.15], gap="medium")

    with col_scan:
        st.markdown('<div class="glass-card reveal-2">', unsafe_allow_html=True)
        st.markdown("#### Uploaded Chest X-Ray")
        st.image(img_pil, caption=f"Input: {uploaded_file.name} (224×224×3)", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_cam:
        st.markdown('<div class="glass-card reveal-2">', unsafe_allow_html=True)
        st.markdown("#### Grad-CAM Explainability")
        if badge == "High Uncertainty" and not force_cam:
            st.warning(
                f"Heatmap hidden due to High Uncertainty ({ts_pct:.1f}% > {high_gate_pct:.1f}% cutoff). "
                "Enable 'Override High-Uncertainty Heatmap Gate' in the sidebar to inspect."
            )
        else:
            try:
                overlay_uint8 = generate_gradcam_overlay(
                    cam_model=models_by_seed[PRIMARY_SEED],
                    tensor_img=tensor_img,
                    img_np=img_np,
                    target_idx=active_idx,
                    suppress_air=suppress_air,
                )
                st.image(
                    overlay_uint8,
                    caption=f"Grad-CAM Overlay ({DISEASES[active_idx]})",
                    use_container_width=True,
                )
            except Exception as exc:
                st.info(f"Grad-CAM overlay unavailable in this environment: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_probs:
        st.markdown('<div id="probabilities-section"></div>', unsafe_allow_html=True)
        st.markdown('<div class="glass-card reveal-3">', unsafe_allow_html=True)
        st.markdown("#### Calibrated Disease Probabilities")
        render_probability_bars(probs)
        st.markdown("</div>", unsafe_allow_html=True)

    # --- OPTIONAL LEFT-RIGHT REVERSAL AUDIT ---
    if compare_reversed:
        st.divider()
        st.subheader("🔄 Anatomical Orientation & Left-Right Reversal Audit")
        st.caption(
            "Comparing canonical orientation vs. horizontally mirrored radiograph (simulating reversed L/R marker placement or situs inversus)."
        )

        rev_pil = ImageOps.mirror(img_pil)
        rev_np, rev_tensor = preprocess_xray(rev_pil)
        rev_res = run_all_uncertainty_methods(
            rev_tensor, models_by_seed, platt_ab, mc_passes=20
        )
        rev_probs = rev_res["cal_probs"]

        r1, r2, r3 = st.columns([1.05, 1.05, 1.15], gap="medium")
        with r1:
            st.image(rev_pil, caption="Horizontally Reversed X-Ray (Mirrored L/R)", use_container_width=True)
        with r2:
            try:
                rev_overlay = generate_gradcam_overlay(
                    cam_model=models_by_seed[PRIMARY_SEED],
                    tensor_img=rev_tensor,
                    img_np=rev_np,
                    target_idx=active_idx,
                    suppress_air=suppress_air,
                )
                st.image(
                    rev_overlay,
                    caption=f"Reversed Grad-CAM ({DISEASES[active_idx]})",
                    use_container_width=True,
                )
            except Exception as exc:
                st.info(f"Reversed Grad-CAM unavailable: {exc}")
        with r3:
            m1, m2, m3 = st.columns(3)
            m1.metric("Temp. Scaling", f"{rev_res['ts_unc_pct']:.1f}%", f"{rev_res['ts_unc_pct'] - ts_pct:+.1f}%")
            m2.metric("MC Dropout", f"{rev_res['mc_unc_pct']:.1f}%", f"{rev_res['mc_unc_pct'] - mc_pct:+.1f}%")
            m3.metric("Ensemble", f"{rev_res['ens_unc_pct']:.1f}%", f"{rev_res['ens_unc_pct'] - ens_pct:+.1f}%")

            delta_df = pd.DataFrame({
                "Pathology": DISEASES,
                "Original (%)": np.round(probs * 100, 2),
                "Reversed (%)": np.round(rev_probs * 100, 2),
                "Shift (Δ%)": np.round((rev_probs - probs) * 100, 2),
            }).sort_values("Original (%)", ascending=False)
            st.dataframe(delta_df, hide_index=True, use_container_width=True)

# ==========================================
# 5. STUDY BENCHMARK CONTEXT EXPANDER
# ==========================================
st.write("")
with st.expander("📊 Study Calibration & Selective Localization Context (NIH ChestX-ray14 & CheXpert OOD)", expanded=False):
    b1, b2, b3 = st.columns(3)
    b1.metric("Mean Grad-CAM IoU (100% Coverage)", "0.2404", "Baseline n = 697 boxed scans")
    b2.metric("Mean Grad-CAM IoU (80% Coverage)", "0.2629", "+0.0225 gain via Temp. Scaling")
    b3.metric("Platt Calibration ECE Reduction", "~97%", "0.3770 → 0.0115 on NIH Test Set")
