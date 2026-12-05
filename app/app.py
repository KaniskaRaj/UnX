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
# 1. PAGE CONFIG & PACS WORKSTATION DESIGN SYSTEM
# ==========================================
st.set_page_config(
    page_title="UnCXR • Clinical Radiology AI Workstation",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        scroll-behavior: smooth;
    }

    code, .mono {
        font-family: 'JetBrains Mono', monospace !important;
    }

    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 3rem;
        max-width: 1340px;
    }

    /* Keyframe Animations */
    @keyframes slideFadeIn {
        0% { opacity: 0; transform: translateY(16px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    @keyframes barGrow {
        from { width: 0%; }
    }

    @keyframes gaugeDraw {
        from { stroke-dashoffset: 251.2; }
    }

    @keyframes beaconGreen {
        0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }
        50% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
    }

    @keyframes beaconAmber {
        0%, 100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.55); }
        50% { box-shadow: 0 0 0 8px rgba(245, 158, 11, 0); }
    }

    @keyframes beaconRed {
        0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55); }
        50% { box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
    }

    .anim-1 { animation: slideFadeIn 0.45s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
    .anim-2 { animation: slideFadeIn 0.65s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
    .anim-3 { animation: slideFadeIn 0.85s cubic-bezier(0.16, 1, 0.3, 1) forwards; }

    /* Top Workstation Command Header */
    .pacs-header {
        position: relative;
        background: radial-gradient(circle at 88% 20%, rgba(14, 165, 233, 0.22), transparent 45%),
                    linear-gradient(135deg, #070d19 0%, #0f172a 55%, #16243d 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 18px;
        padding: 1.55rem 2rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 18px 40px -15px rgba(2, 6, 23, 0.55);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }
    .pacs-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(14, 165, 233, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.38);
        color: #38bdf8;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .pacs-title {
        color: #f8fafc !important;
        font-size: 1.85rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        margin: 8px 0 4px 0 !important;
    }
    .pacs-sub {
        color: #94a3b8 !important;
        font-size: 0.90rem !important;
        margin: 0 !important;
    }
    .pacs-status-cluster {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
    }
    .pacs-chip {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 8px 14px;
        text-align: left;
    }
    .pacs-chip-label {
        font-size: 0.68rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 700;
    }
    .pacs-chip-val {
        font-size: 0.88rem;
        color: #f1f5f9;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Step Section Divider */
    .step-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 0.35rem 0 0.65rem 0;
    }
    .step-num {
        background: linear-gradient(135deg, #0284c7, #2563eb);
        color: #ffffff;
        font-size: 0.72rem;
        font-weight: 800;
        padding: 3px 10px;
        border-radius: 999px;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .step-label {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        opacity: 0.82;
    }

    /* Step 1 Primary Diagnostic Verdict Card */
    .verdict-card {
        border-radius: 16px;
        padding: 1.35rem 1.65rem;
        margin-bottom: 1.15rem;
        border: 1px solid;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
        box-shadow: 0 12px 28px -10px rgba(0, 0, 0, 0.14);
    }
    .verdict-normal {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(5, 150, 105, 0.05));
        border-color: rgba(16, 185, 129, 0.45);
    }
    .verdict-positive {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.15), rgba(37, 99, 235, 0.06));
        border-color: rgba(56, 189, 248, 0.50);
    }
    .verdict-kicker {
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        opacity: 0.8;
    }
    .verdict-main {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 3px 0 4px 0;
    }
    .verdict-sub {
        font-size: 0.88rem;
        opacity: 0.88;
    }
    .verdict-score-pill {
        padding: 10px 18px;
        border-radius: 14px;
        text-align: center;
        font-family: 'JetBrains Mono', monospace;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: var(--secondary-background-color);
    }

    /* Step 2 Safety Triage Strip */
    .triage-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        padding: 0.9rem 1.35rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        border: 1px solid;
    }
    .triage-low {
        background: rgba(16, 185, 129, 0.10);
        border-color: rgba(16, 185, 129, 0.38);
    }
    .triage-med {
        background: rgba(245, 158, 11, 0.11);
        border-color: rgba(245, 158, 11, 0.42);
    }
    .triage-high {
        background: rgba(239, 68, 68, 0.12);
        border-color: rgba(239, 68, 68, 0.45);
    }
    .beacon {
        width: 11px;
        height: 11px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 10px;
    }
    .beacon-green { background: #10b981; animation: beaconGreen 2s infinite; }
    .beacon-amber { background: #f59e0b; animation: beaconAmber 1.8s infinite; }
    .beacon-red   { background: #ef4444; animation: beaconRed 1.5s infinite; }

    /* Workstation Panels & Dark Radiograph Lightbox */
    .ws-panel {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    }
    .ws-panel:hover {
        border-color: rgba(56, 189, 248, 0.48);
        box-shadow: 0 14px 30px -12px rgba(0, 0, 0, 0.22);
    }
    .panel-title {
        font-size: 0.95rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin-bottom: 0.75rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .lightbox-frame {
        background: #05080f;
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 8px;
        box-shadow: inset 0 0 24px rgba(0, 0, 0, 0.85);
    }

    /* Animated Probability Bars */
    .prob-item {
        margin-bottom: 0.82rem;
    }
    .prob-meta {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.86rem;
        margin-bottom: 5px;
    }
    .prob-bar-bg {
        position: relative;
        width: 100%;
        height: 9px;
        background: rgba(128, 128, 128, 0.18);
        border-radius: 999px;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 999px;
        animation: barGrow 0.85s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }
    .prob-cutoff {
        position: absolute;
        top: -3px;
        bottom: -3px;
        width: 2px;
        background: #f43f5e;
        border-radius: 2px;
    }

    /* Radial Gauge Cards for Uncertainty Methods */
    .gauge-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 16px;
        padding: 1.3rem 1.35rem;
        text-align: center;
        transition: transform 0.22s ease, border-color 0.22s ease;
    }
    .gauge-card:hover {
        transform: translateY(-4px);
        border-color: #38bdf8;
    }
    .gauge-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-bottom: 0.75rem;
    }

    /* Sleek Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: var(--secondary-background-color);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.18);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0284c7, #2563eb) !important;
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. CONSTANTS & MODEL LOADING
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
TEMP_SCALAR = 1.1358

# Empirical validation normalization scales for intuitive 0-100% gauges
MC_STD_SCALE = 0.030
ENS_STD_SCALE = 0.150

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
def load_ensemble_models(seeds=ENSEMBLE_SEEDS):
    src_path = str(BASE_DIR / "src")
    if src_path not in sys.path:
        sys.path.append(src_path)
    from explainability_iou import build_model

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    models_by_seed = {}
    status = {}

    for seed in seeds:
        url = RELEASE_URLS[seed]
        ckpt_path = CKPT_DIR / f"seed{seed}.pt"
        present = ckpt_path.exists()
        if not present:
            try:
                urllib.request.urlretrieve(url, ckpt_path)
                present = ckpt_path.exists()
            except Exception as exc:
                status[seed] = f"download failed: {exc}"

        model = build_model(num_classes=len(DISEASES), dropout_rate=0.2)
        if present:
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
    a_path = PREDS_DIR / f"platt_seed{PRIMARY_SEED}_a.npy"
    b_path = PREDS_DIR / f"platt_seed{PRIMARY_SEED}_b.npy"
    if a_path.exists() and b_path.exists():
        return np.load(a_path), np.load(b_path)
    return None


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _binary_entropy_pct(probs: np.ndarray) -> float:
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
    loaded_seeds = [s for s in ENSEMBLE_SEEDS if s in models_by_seed]
    primary_seed = PRIMARY_SEED if PRIMARY_SEED in models_by_seed else loaded_seeds[0]
    primary_model = models_by_seed[primary_seed]

    raw_logits_by_seed = {}
    with torch.no_grad():
        for seed in loaded_seeds:
            models_by_seed[seed].eval()
            raw_logits_by_seed[seed] = models_by_seed[seed](tensor_img).squeeze(0).cpu().numpy()

    logits_primary = raw_logits_by_seed[primary_seed]

    # Step 1: Per-Class Platt Calibrated Probabilities
    if platt_ab is not None:
        a10, b10 = platt_ab
        cal_probs = _sigmoid_np(a10 * logits_primary + b10)
    else:
        cal_probs = _sigmoid_np(logits_primary / TEMP_SCALAR)

    # Step 2a: Temperature Scaling Uncertainty (%)
    ts_probs = _sigmoid_np(logits_primary / TEMP_SCALAR)
    ts_unc_pct = _binary_entropy_pct(ts_probs)

    # Step 2b: MC Dropout Uncertainty (%) — 20 Stochastic Forward Passes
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

    mc_stack = np.stack(mc_samples, axis=0)
    mc_std = float(np.mean(np.std(mc_stack, axis=0)))
    mc_unc_pct = min((mc_std / MC_STD_SCALE) * 100.0, 100.0)

    # Step 2c: Deep Ensemble Uncertainty (%) — Cross-model epistemic disagreement
    ens_stack = np.stack(
        [_sigmoid_np(raw_logits_by_seed[s] / TEMP_SCALAR) for s in loaded_seeds],
        axis=0,
    )
    ens_std = float(np.mean(np.std(ens_stack, axis=0)))
    ens_unc_pct = min((ens_std / ENS_STD_SCALE) * 100.0, 100.0)

    return {
        "cal_probs": cal_probs,
        "ts_unc_pct": ts_unc_pct,
        "mc_unc_pct": mc_unc_pct,
        "mc_raw_std": mc_std,
        "ens_unc_pct": ens_unc_pct,
        "ens_raw_std": ens_std,
        "active_ensemble_count": len(loaded_seeds),
    }


def generate_gradcam_overlay(
    cam_model,
    tensor_img: torch.Tensor,
    img_np: np.ndarray,
    target_idx: int,
    suppress_air: bool = True,
) -> np.ndarray:
    """Grad-CAM with DenseNet 7x7 border-padding suppression and thoracic anatomical masking."""
    cam_model.eval()
    target_layers = [cam_model.features[-1]]

    with GradCAM(model=cam_model, target_layers=target_layers) as cam:
        grayscale_cam = cam(
            input_tensor=tensor_img,
            targets=[ClassifierOutputTarget(target_idx)],
        )[0, :]

    if suppress_air:
        h, w = grayscale_cam.shape
        y_grid, x_grid = np.ogrid[:h, :w]
        edge_dist = np.minimum.reduce([y_grid, h - 1 - y_grid, x_grid, w - 1 - x_grid])
        border_taper = np.clip(edge_dist / (0.12 * min(h, w)), 0.0, 1.0).astype(np.float32)

        cy, cx = 0.48 * h, 0.50 * w
        ry, rx = 0.36 * h, 0.38 * w
        thorax_mask = np.exp(-0.5 * (((y_grid - cy) / ry) ** 2 + ((x_grid - cx) / rx) ** 2)).astype(np.float32)

        gray_img = np.mean(img_np, axis=2)
        body_mask = cv2.GaussianBlur((gray_img > 0.05).astype(np.float32), (15, 15), 0)

        grayscale_cam = grayscale_cam * border_taper * thorax_mask * body_mask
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
            "beacon-green",
            "LOW UNCERTAINTY — High Localization Reliability (Retained in 80% Coverage)",
        )
    elif primary_unc_pct < high_cutoff_pct:
        return (
            "Medium Uncertainty",
            "triage-med",
            "beacon-amber",
            "MEDIUM UNCERTAINTY — Interpret Localization with Clinical Caution",
        )
    else:
        return (
            "High Uncertainty",
            "triage-high",
            "beacon-red",
            "HIGH UNCERTAINTY — Abstain & Defer to Radiologist (Top 20% Filtered)",
        )


def render_probability_bars(probs: np.ndarray, disease_thresh_pct: float):
    paired = sorted(zip(DISEASES, probs), key=lambda x: x[1], reverse=True)
    html = ""
    for disease, p in paired:
        prob_pct = float(p) * 100.0
        bar_w = min(max(prob_pct, 1.5), 100.0)
        is_pos = prob_pct >= disease_thresh_pct
        bar_grad = (
            "linear-gradient(90deg, #0284c7, #38bdf8)"
            if is_pos
            else "linear-gradient(90deg, #475569, #64748b)"
        )
        badge = (
            "<span style='background:rgba(14,165,233,0.16); color:#38bdf8; border:1px solid rgba(56,189,248,0.4); "
            "padding:1px 7px; border-radius:999px; font-size:0.68rem; font-weight:700; margin-left:6px;'>DETECTED</span>"
            if is_pos
            else ""
        )
        weight = "700" if is_pos else "500"
        html += f"""
        <div class="prob-item">
            <div class="prob-meta">
                <span style="font-weight:{weight};">{disease}{badge}</span>
                <span class="mono" style="font-weight:700;">{prob_pct:.2f}%</span>
            </div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{bar_w:.1f}%; background:{bar_grad};"></div>
                <div class="prob-cutoff" style="left:{min(disease_thresh_pct, 99.0):.1f}%;" title="Threshold: {disease_thresh_pct:.1f}%"></div>
            </div>
        </div>
        """
    html += (
        f"<div style='font-size:0.75rem; opacity:0.75; margin-top:8px;'>"
        f"Crimson marker indicates the <b>{disease_thresh_pct:.1f}%</b> clinical detection cutoff.</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_radial_gauge_card(
    title: str,
    rank_label: str,
    pct: float,
    subtitle: str,
    accent_hex: str,
    pill_bg: str,
    pill_fg: str,
    anim_cls: str,
):
    circumference = 251.2  # 2 * pi * 40
    clamped = min(max(pct, 0.0), 100.0)
    offset = circumference * (1.0 - clamped / 100.0)
    st.markdown(
        f"""
        <div class="gauge-card {anim_cls}">
            <span class="gauge-badge" style="background:{pill_bg}; color:{pill_fg};">{rank_label}</span>
            <div style="font-size:0.80rem; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; opacity:0.82; margin-bottom:8px;">
                {title}
            </div>
            <svg width="116" height="116" viewBox="0 0 100 100" style="display:block; margin:0 auto 8px auto;">
                <circle cx="50" cy="50" r="40" fill="none" stroke="rgba(128,128,128,0.20)" stroke-width="9" />
                <circle cx="50" cy="50" r="40" fill="none" stroke="{accent_hex}" stroke-width="9"
                        stroke-linecap="round"
                        stroke-dasharray="{circumference}"
                        stroke-dashoffset="{offset:.1f}"
                        transform="rotate(-90 50 50)"
                        style="animation: gaugeDraw 0.9s ease-out forwards;" />
                <text x="50" y="54" text-anchor="middle" fill="currentColor"
                      font-family="JetBrains Mono, monospace" font-size="18" font-weight="800">
                    {pct:.1f}%
                </text>
            </svg>
            <div style="font-size:0.80rem; opacity:0.82;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


models_by_seed, ckpt_status = load_ensemble_models(ENSEMBLE_SEEDS)
platt_ab = load_primary_platt_params()
loaded_count = sum(1 for s in ENSEMBLE_SEEDS if ckpt_status.get(s) == "loaded")

# ==========================================
# 3. WORKSTATION COMMAND HEADER & SIDEBAR
# ==========================================
st.markdown(
    f"""
    <div class="pacs-header anim-1">
        <div>
            <span class="pacs-badge">● PACS AI WORKSTATION • NIH-14 & CHEXPERT</span>
            <h1 class="pacs-title">UnCXR Radiology Intelligence</h1>
            <p class="pacs-sub">Sequential Calibrated Pathology Screening → Multi-Method Uncertainty Triage → Anatomical Grad-CAM</p>
        </div>
        <div class="pacs-status-cluster">
            <div class="pacs-chip">
                <div class="pacs-chip-label">Calibration</div>
                <div class="pacs-chip-val">{'PLATT ACTIVE' if platt_ab is not None else 'TEMP SCALE'}</div>
            </div>
            <div class="pacs-chip">
                <div class="pacs-chip-label">Ensemble</div>
                <div class="pacs-chip-val">{loaded_count}/{len(ENSEMBLE_SEEDS)} MODELS</div>
            </div>
            <div class="pacs-chip">
                <div class="pacs-chip-label">MC Dropout</div>
                <div class="pacs-chip-val">20 PASSES</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🫁 Workstation Controls")
    st.caption("DenseNet-121 • Clinical Triage & Explainability")
    st.divider()

    disease_thresh_pct = st.slider(
        "Pathology Detection Threshold (%)",
        min_value=5.0,
        max_value=80.0,
        value=25.0,
        step=2.5,
        help="Scans with all calibrated probabilities below this threshold are classified as Normal.",
    )
    high_gate_pct = st.slider(
        "Uncertainty Abstention Gate (%)",
        min_value=40.0,
        max_value=95.0,
        value=75.0,
        step=2.5,
        help="Suppresses Grad-CAM heatmap when Temperature-Scaled predictive uncertainty exceeds this cutoff.",
    )
    target_choice = st.selectbox(
        "Grad-CAM Target Pathology",
        ["Auto (Major Finding)"] + DISEASES,
        index=0,
    )
    suppress_air = st.checkbox(
        "Anatomical Thoracic & Border Masking",
        value=True,
        help="Removes DenseNet 7×7 zero-padding border artifacts and sub-diaphragmatic corner activations.",
    )
    force_cam = st.checkbox(
        "Override High-Uncertainty Heatmap Gate",
        value=False,
        help="Force-display Grad-CAM even when uncertainty exceeds the abstention gate.",
    )
    st.divider()
    with st.expander("System Diagnostics", expanded=False):
        st.write(f"**Primary Backbone:** `{ckpt_status.get(PRIMARY_SEED, 'unknown')}`")
        st.write(f"**Platt Calibration:** `{'Active' if platt_ab is not None else 'Temp Fallback'}`")
        st.write(f"**Ensemble Checkpoints:** `{loaded_count}/{len(ENSEMBLE_SEEDS)} active`")
        st.write("**Stochastic MC Passes:** `20` (`p = 0.2`)")
    st.warning("⚠️ **Research prototype — not cleared for primary clinical diagnosis.**")

# ==========================================
# 4. RADIOGRAPH UPLOAD & SEQUENTIAL WORKFLOW
# ==========================================
uploaded_file = st.file_uploader(
    "Upload Frontal Chest Radiograph (PNG / JPG)",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is None:
    st.markdown(
        """
        <div class="ws-panel anim-2" style="text-align:center; padding:3rem 1.5rem; margin-top:0.5rem;">
            <div style="font-size:2.4rem; margin-bottom:0.5rem;">🩻</div>
            <div style="font-size:1.18rem; font-weight:800; margin-bottom:0.4rem;">Awaiting Chest Radiograph</div>
            <div style="opacity:0.8; max-width:600px; margin:0 auto; font-size:0.92rem; line-height:1.55;">
                Drop a frontal chest X-ray above to initiate the two-stage clinical pipeline:<br>
                <b>Stage 1:</b> Predict Per-Class Platt calibrated probabilities & classify the Major Finding (or <b>Normal</b> if below threshold).<br>
                <b>Stage 2:</b> Evaluate Temperature Scaling, 20-pass MC Dropout, 3-Model Ensemble uncertainty & Grad-CAM.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    with st.status("Stage 1: Predicting calibrated pathology probabilities → Stage 2: Evaluating uncertainty & Grad-CAM...", expanded=False) as status:
        img_pil = Image.open(uploaded_file).convert("RGB")
        img_np, tensor_img = preprocess_xray(img_pil)
        res = run_all_uncertainty_methods(
            tensor_img, models_by_seed, platt_ab, mc_passes=20
        )
        probs = res["cal_probs"]
        ts_pct = res["ts_unc_pct"]
        mc_pct = res["mc_unc_pct"]
        ens_pct = res["ens_unc_pct"]
        status.update(label="Workstation analysis complete", state="complete")

    top_idx = int(np.argmax(probs)) if np.any(probs > 0) else 0
    top_prob_pct = float(probs[top_idx]) * 100.0
    is_normal = top_prob_pct < disease_thresh_pct

    positive_findings = [
        (DISEASES[i], float(probs[i]) * 100.0)
        for i in np.argsort(probs)[::-1]
        if float(probs[i]) * 100.0 >= disease_thresh_pct
    ]

    active_idx = top_idx if target_choice == "Auto (Major Finding)" else DISEASES.index(target_choice)
    primary_cam_model = models_by_seed.get(PRIMARY_SEED, next(iter(models_by_seed.values())))

    # ==========================================
    # STAGE 1: CALIBRATED PATHOLOGY & MAJOR FINDING / NORMAL
    # ==========================================
    st.markdown(
        '<div class="step-header anim-1"><span class="step-num">Stage 1</span>'
        '<span class="step-label">Calibrated Pathology Prediction & Major Finding</span></div>',
        unsafe_allow_html=True,
    )

    if is_normal:
        st.markdown(
            f"""
            <div class="verdict-card verdict-normal anim-1">
                <div>
                    <div class="verdict-kicker" style="color:#10b981;">Primary Screening Verdict</div>
                    <div class="verdict-main" style="color:#10b981;">NORMAL — No Significant Pathology Detected</div>
                    <div class="verdict-sub">
                        All 7 calibrated pathology probabilities fall below the <b>{disease_thresh_pct:.1f}%</b> detection threshold
                        (highest sub-threshold signal: <b>{DISEASES[top_idx]}</b> at <b>{top_prob_pct:.2f}%</b>).
                    </div>
                </div>
                <div class="verdict-score-pill">
                    <div style="font-size:0.68rem; opacity:0.72; text-transform:uppercase;">Peak Signal</div>
                    <div style="font-size:1.25rem; font-weight:800; color:#10b981;">{top_prob_pct:.2f}%</div>
                    <div style="font-size:0.72rem; opacity:0.75;">Cutoff: {disease_thresh_pct:.1f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        co_str = ""
        if len(positive_findings) > 1:
            others = ", ".join(f"{name} ({score:.2f}%)" for name, score in positive_findings[1:])
            co_str = f" &nbsp;•&nbsp; Co-occurring above threshold: <b>{others}</b>"

        st.markdown(
            f"""
            <div class="verdict-card verdict-positive anim-1">
                <div>
                    <div class="verdict-kicker" style="color:#38bdf8;">Major Diagnostic Finding</div>
                    <div class="verdict-main" style="color:#38bdf8;">{DISEASES[top_idx].upper()}</div>
                    <div class="verdict-sub">
                        Exceeds the <b>{disease_thresh_pct:.1f}%</b> clinical detection threshold{co_str}
                    </div>
                </div>
                <div class="verdict-score-pill">
                    <div style="font-size:0.68rem; opacity:0.72; text-transform:uppercase;">Calibrated Prob.</div>
                    <div style="font-size:1.35rem; font-weight:800; color:#38bdf8;">{top_prob_pct:.2f}%</div>
                    <div style="font-size:0.72rem; opacity:0.75;">Cutoff: {disease_thresh_pct:.1f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==========================================
    # STAGE 2: UNCERTAINTY METHODS & EXPLAINABILITY
    # ==========================================
    st.markdown(
        '<div class="step-header anim-2"><span class="step-num">Stage 2</span>'
        '<span class="step-label">Uncertainty Quantification, Triage Gate & Explainability</span></div>',
        unsafe_allow_html=True,
    )

    badge, banner_cls, beacon_cls, title_msg = classify_triage_tier(
        ts_pct, low_cutoff_pct=55.0, high_cutoff_pct=high_gate_pct
    )

    st.markdown(
        f"""
        <div class="triage-strip {banner_cls} anim-2">
            <div style="display:flex; align-items:center;">
                <span class="beacon {beacon_cls}"></span>
                <div>
                    <div style="font-weight:800; font-size:0.96rem;">{title_msg}</div>
                    <div style="font-size:0.83rem; opacity:0.88;">
                        Temp. Scaling: <b class="mono">{ts_pct:.1f}%</b> &nbsp;•&nbsp;
                        MC Dropout: <b class="mono">{mc_pct:.1f}%</b> &nbsp;•&nbsp;
                        Deep Ensemble: <b class="mono">{ens_pct:.1f}%</b> &nbsp;•&nbsp;
                        Abstention Gate: <b class="mono">{high_gate_pct:.1f}%</b>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_diag, tab_uq, tab_flip, tab_bench = st.tabs([
        "🩻 Probabilities & Lightbox",
        "📊 Uncertainty Gauges (3x)",
        "🔄 Left-Right Reversal Audit",
        "📈 Study Benchmarks",
    ])

    # ==========================================
    # TAB 1: CALIBRATED PROBABILITIES & RADIOGRAPH LIGHTBOX
    # ==========================================
    with tab_diag:
        col_probs, col_scan, col_cam = st.columns([1.15, 1.0, 1.0], gap="medium")

        with col_probs:
            st.markdown('<div class="ws-panel anim-1">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title"><span>Calibrated Disease Probabilities</span><span class="mono" style="font-size:0.75rem; opacity:0.7;">PLATT SCALED</span></div>', unsafe_allow_html=True)
            render_probability_bars(probs, disease_thresh_pct)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_scan:
            st.markdown('<div class="ws-panel anim-2">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title"><span>Input Radiograph</span><span class="mono" style="font-size:0.75rem; opacity:0.7;">224×224</span></div>', unsafe_allow_html=True)
            st.markdown('<div class="lightbox-frame">', unsafe_allow_html=True)
            st.image(img_pil, caption=uploaded_file.name, use_container_width=True)
            st.markdown("</div></div>", unsafe_allow_html=True)

        with col_cam:
            st.markdown('<div class="ws-panel anim-2">', unsafe_allow_html=True)
            st.markdown(f'<div class="panel-title"><span>Grad-CAM Saliency</span><span class="mono" style="font-size:0.75rem; color:#38bdf8;">{DISEASES[active_idx].upper()}</span></div>', unsafe_allow_html=True)
            if badge == "High Uncertainty" and not force_cam:
                st.warning(
                    f"Heatmap suppressed due to High Uncertainty ({ts_pct:.1f}% > {high_gate_pct:.1f}% gate). "
                    "Enable 'Override High-Uncertainty Heatmap Gate' in the sidebar to inspect."
                )
            else:
                if is_normal and target_choice == "Auto (Major Finding)":
                    st.caption(f"Normal scan (< {disease_thresh_pct:.1f}%); showing sub-threshold activation for {DISEASES[active_idx]}.")
                try:
                    overlay_uint8 = generate_gradcam_overlay(
                        cam_model=primary_cam_model,
                        tensor_img=tensor_img,
                        img_np=img_np,
                        target_idx=active_idx,
                        suppress_air=suppress_air,
                    )
                    st.markdown('<div class="lightbox-frame">', unsafe_allow_html=True)
                    st.image(
                        overlay_uint8,
                        caption=f"Anatomical Saliency ({DISEASES[active_idx]})",
                        use_container_width=True,
                    )
                    st.markdown("</div>", unsafe_allow_html=True)
                except Exception as exc:
                    st.info(f"Grad-CAM overlay unavailable: {exc}")
            st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================
    # TAB 2: ANIMATED RADIAL UNCERTAINTY GAUGES
    # ==========================================
    with tab_uq:
        st.markdown("#### Multi-Method Uncertainty Quantification")
        st.caption(
            "Comparing calibrated predictive entropy against stochastic dropout and cross-model ensemble disagreement."
        )
        g1, g2, g3 = st.columns(3, gap="medium")

        with g1:
            render_radial_gauge_card(
                title="Temperature Scaling",
                rank_label="RANK #1 • AUPRC 0.4818",
                pct=ts_pct,
                subtitle=f"Predictive Entropy (T = {TEMP_SCALAR})",
                accent_hex="#0ea5e9",
                pill_bg="rgba(14, 165, 233, 0.16)",
                pill_fg="#38bdf8",
                anim_cls="anim-1",
            )

        with g2:
            render_radial_gauge_card(
                title="MC Dropout (20 Passes)",
                rank_label="RANK #2 • AUPRC 0.4415",
                pct=mc_pct,
                subtitle=f"Epistemic Std: {res['mc_raw_std']:.4f}",
                accent_hex="#8b5cf6",
                pill_bg="rgba(139, 92, 246, 0.16)",
                pill_fg="#a78bfa",
                anim_cls="anim-2",
            )

        with g3:
            render_radial_gauge_card(
                title=f"Deep Ensemble ({res['active_ensemble_count']} Models)",
                rank_label="RANK #3 • AUPRC 0.3945",
                pct=ens_pct,
                subtitle=f"Ensemble Std: {res['ens_raw_std']:.4f}",
                accent_hex="#14b8a6",
                pill_bg="rgba(20, 184, 166, 0.16)",
                pill_fg="#2dd4bf",
                anim_cls="anim-3",
            )

    # ==========================================
    # TAB 3: LEFT-RIGHT REVERSAL AUDIT
    # ==========================================
    with tab_flip:
        st.markdown("#### Anatomical Orientation & Left-Right Reversal Audit")
        st.caption(
            "Evaluates spatial lateralization robustness by comparing canonical orientation against a horizontally mirrored radiograph."
        )

        rev_pil = ImageOps.mirror(img_pil)
        rev_np, rev_tensor = preprocess_xray(rev_pil)
        rev_res = run_all_uncertainty_methods(
            rev_tensor, models_by_seed, platt_ab, mc_passes=20
        )
        rev_probs = rev_res["cal_probs"]

        r1, r2, r3 = st.columns([1.0, 1.0, 1.25], gap="medium")
        with r1:
            st.markdown('<div class="ws-panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title"><span>Original Grad-CAM</span><span class="mono" style="font-size:0.74rem; opacity:0.7;">CANONICAL</span></div>', unsafe_allow_html=True)
            try:
                orig_overlay = generate_gradcam_overlay(
                    cam_model=primary_cam_model,
                    tensor_img=tensor_img,
                    img_np=img_np,
                    target_idx=active_idx,
                    suppress_air=suppress_air,
                )
                st.markdown('<div class="lightbox-frame">', unsafe_allow_html=True)
                st.image(orig_overlay, caption=f"Original ({DISEASES[active_idx]})", use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
            except Exception as exc:
                st.info(f"Unavailable: {exc}")
            st.markdown("</div>", unsafe_allow_html=True)

        with r2:
            st.markdown('<div class="ws-panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title"><span>Mirrored Grad-CAM</span><span class="mono" style="font-size:0.74rem; color:#f59e0b;">L/R FLIPPED</span></div>', unsafe_allow_html=True)
            try:
                rev_overlay = generate_gradcam_overlay(
                    cam_model=primary_cam_model,
                    tensor_img=rev_tensor,
                    img_np=rev_np,
                    target_idx=active_idx,
                    suppress_air=suppress_air,
                )
                st.markdown('<div class="lightbox-frame">', unsafe_allow_html=True)
                st.image(rev_overlay, caption=f"Reversed L/R ({DISEASES[active_idx]})", use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
            except Exception as exc:
                st.info(f"Unavailable: {exc}")
            st.markdown("</div>", unsafe_allow_html=True)

        with r3:
            st.markdown('<div class="ws-panel">', unsafe_allow_html=True)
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
            st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================
    # TAB 4: STUDY BENCHMARKS
    # ==========================================
    with tab_bench:
        st.markdown("#### Calibration & Selective Localization Validation Benchmarks")
        st.caption("Evaluated on NIH ChestX-ray14 (25,596 test scans; n = 697 bounding-box scans) & CheXpert OOD.")
        b1, b2, b3 = st.columns(3, gap="medium")
        with b1:
            st.markdown('<div class="ws-panel">', unsafe_allow_html=True)
            st.metric("Mean Grad-CAM IoU (100% Coverage)", "0.2404", "Baseline n = 697 boxed scans")
            st.markdown("</div>", unsafe_allow_html=True)
        with b2:
            st.markdown('<div class="ws-panel">', unsafe_allow_html=True)
            st.metric("Mean Grad-CAM IoU (80% Coverage)", "0.2629", "+0.0225 gain via Temp. Scaling")
            st.markdown("</div>", unsafe_allow_html=True)
        with b3:
            st.markdown('<div class="ws-panel">', unsafe_allow_html=True)
            st.metric("Platt Calibration ECE Reduction", "~97%", "0.3770 → 0.0115 on NIH Test Set")
            st.markdown("</div>", unsafe_allow_html=True)
