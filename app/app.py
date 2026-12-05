from datetime import datetime, timezone
import io
import json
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

st.set_page_config(
    page_title="UnCXR · Thoracic Screening & Uncertainty",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 1. CLINICAL INSTRUMENT DESIGN SYSTEM
# ==========================================
OK = "#22c55e"
WARN = "#eab308"
BAD = "#ef4444"
ACCENT = "#38bdf8"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    code, .mono, [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Top Instrument Bar */
    .ws-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 1.35rem;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .ws-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .ws-subtitle {
        font-size: 0.84rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }
    .ws-meta {
        display: flex;
        gap: 1.25rem;
        font-size: 0.78rem;
        color: #94a3b8;
        font-family: 'JetBrains Mono', monospace;
    }
    .ws-meta span strong {
        color: #e2e8f0;
        font-weight: 600;
    }

    /* Section Eyebrow */
    .sec-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #64748b;
        margin: 1.15rem 0 0.55rem 0;
    }

    /* Verdict & Triage Surfaces */
    .verdict-box {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-left: 3px solid var(--accent);
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
    }
    .verdict-eyebrow {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--accent);
    }
    .verdict-headline {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0.2rem 0 0.3rem 0;
    }
    .verdict-desc {
        font-size: 0.86rem;
        color: #94a3b8;
        line-height: 1.45;
    }

    .triage-box {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 0.85rem 1.15rem;
        margin-bottom: 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .triage-left {
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--c);
        margin-top: 0.42rem;
        flex-shrink: 0;
    }
    .triage-title {
        font-size: 0.92rem;
        font-weight: 600;
        color: #f1f5f9;
    }
    .triage-sub {
        font-size: 0.81rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }
    .ood-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 500;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        border: 1px solid var(--c);
        color: var(--c);
        background: rgba(15, 23, 42, 0.9);
        white-space: nowrap;
    }

    /* Probability Rows */
    .p-row {
        display: grid;
        grid-template-columns: 118px 1fr 68px;
        align-items: center;
        gap: 0.75rem;
        padding: 0.42rem 0;
        border-bottom: 1px solid rgba(30, 41, 59, 0.55);
        font-size: 0.85rem;
    }
    .p-row:last-of-type {
        border-bottom: none;
    }
    .p-track {
        position: relative;
        height: 6px;
        background: #1e293b;
        border-radius: 3px;
    }
    .p-fill {
        height: 100%;
        border-radius: 3px;
        transition: width 0.25s ease;
    }
    .p-cut {
        position: absolute;
        top: -4px;
        bottom: -4px;
        width: 1.5px;
        background: #f87171;
    }
    .p-val {
        text-align: right;
        font-size: 0.82rem;
        color: #cbd5e1;
    }

    /* Clean Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 8px !important;
        border-color: #1e293b !important;
        background: #0f172a !important;
    }

    .card-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.84rem;
        font-weight: 600;
        color: #e2e8f0;
        padding-bottom: 0.55rem;
        margin-bottom: 0.65rem;
        border-bottom: 1px solid #1e293b;
    }
    .card-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 500;
        color: #64748b;
    }

    .muted-note {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 0.55rem;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid #1e293b;
        margin-top: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.65rem 0.15rem;
        font-size: 0.86rem;
        font-weight: 500;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        color: #f8fafc !important;
        border-bottom: 2px solid #38bdf8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. CONSTANTS & MODEL PIPELINE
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
MC_STD_SCALE = 0.030
ENS_STD_SCALE = 0.150
OOD_ENS_PCT_THRESHOLD = 55.0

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

    if platt_ab is not None:
        a10, b10 = platt_ab
        cal_probs = _sigmoid_np(a10 * logits_primary + b10)
    else:
        cal_probs = _sigmoid_np(logits_primary / TEMP_SCALAR)

    ts_probs = _sigmoid_np(logits_primary / TEMP_SCALAR)
    ts_unc_pct = _binary_entropy_pct(ts_probs)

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


@st.cache_data(show_spinner=False)
def cached_analysis(file_bytes: bytes, mirrored: bool, _models, _platt) -> dict:
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    if mirrored:
        img = ImageOps.mirror(img)
    _, tensor_img = preprocess_xray(img)
    return run_all_uncertainty_methods(tensor_img, _models, _platt, mc_passes=20)


@st.cache_data(show_spinner=False)
def cached_gradcam_overlay(
    file_bytes: bytes,
    mirrored: bool,
    target_idx: int,
    suppress_air: bool,
    alpha: float,
    _cam_model,
) -> np.ndarray:
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    if mirrored:
        img = ImageOps.mirror(img)
    img_np, tensor_img = preprocess_xray(img)
    _cam_model.eval()
    target_layers = [_cam_model.features[-1]]

    with GradCAM(model=_cam_model, target_layers=target_layers) as cam:
        grayscale_cam = cam(
            input_tensor=tensor_img,
            targets=[ClassifierOutputTarget(target_idx)],
        )[0, :]

    if suppress_air:
        h, w = grayscale_cam.shape
        y_grid, x_grid = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        y_norm = y_grid / float(h)
        x_norm = x_grid / float(w)
        lung_box = (
            (y_norm >= 0.14) & (y_norm <= 0.66) &
            (x_norm >= 0.16) & (x_norm <= 0.84)
        ).astype(np.float32)
        lung_mask = cv2.GaussianBlur(lung_box, (31, 31), 0)
        gray_img = np.mean(img_np, axis=2)
        body_mask = cv2.GaussianBlur((gray_img > 0.05).astype(np.float32), (15, 15), 0)
        grayscale_cam = grayscale_cam * lung_mask * body_mask
        peak = float(grayscale_cam.max())
        if peak > 0:
            grayscale_cam = np.clip(grayscale_cam / max(peak, 0.25), 0.0, 1.0)

    heatmap_color = cv2.applyColorMap(np.uint8(255 * grayscale_cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.clip((1.0 - alpha) * img_np + alpha * heatmap_rgb, 0.0, 1.0)
    return (overlay * 255).astype(np.uint8)


def classify_triage_tier(primary_unc_pct: float, low_cutoff_pct: float = 55.0, high_cutoff_pct: float = 75.0):
    if primary_unc_pct < low_cutoff_pct:
        return (
            "Low Uncertainty",
            OK,
            "High localization reliability (retained within 80% selective coverage).",
        )
    elif primary_unc_pct < high_cutoff_pct:
        return (
            "Medium Uncertainty",
            WARN,
            "Interpret saliency with caution alongside clinical context.",
        )
    else:
        return (
            "High Uncertainty",
            BAD,
            "Abstain and defer to radiologist review (top 20% uncertainty filter).",
        )


def describe_uncertainty_source(ts_pct: float, ens_pct: float) -> str:
    if ens_pct >= OOD_ENS_PCT_THRESHOLD and ts_pct >= 70.0:
        return "Overlapping thoracic opacities combined with elevated inter-seed disagreement (possible OOD or atypical scan)."
    elif ens_pct >= OOD_ENS_PCT_THRESHOLD:
        return "Inter-seed ensemble disagreement elevated — check for out-of-distribution acquisition, contrast, or orientation shift."
    elif ts_pct >= 70.0:
        return "Elevated predictive entropy across correlated thoracic findings (e.g., Effusion, Consolidation, Atelectasis)."
    return "Consistent cross-seed agreement and calibrated posterior distribution."


def render_probability_bars(probs: np.ndarray, disease_thresh_pct: float):
    paired = sorted(zip(DISEASES, probs), key=lambda x: x[1], reverse=True)
    html = ""
    for disease, p in paired:
        prob_pct = float(p) * 100.0
        bar_w = min(max(prob_pct, 1.5), 100.0)
        is_pos = prob_pct >= disease_thresh_pct
        bar_color = ACCENT if is_pos else "#334155"
        name_style = "color:#f8fafc; font-weight:600;" if is_pos else "color:#94a3b8; font-weight:400;"
        tag_html = (
            " <span style='font-family:JetBrains Mono,monospace; font-size:0.66rem; color:#38bdf8;'>[POS]</span>"
            if is_pos
            else ""
        )
        html += (
            f'<div class="p-row">'
            f'<span style="{name_style}">{disease}{tag_html}</span>'
            f'<div class="p-track">'
            f'<div class="p-fill" style="width:{bar_w:.1f}%; background:{bar_color};"></div>'
            f'<div class="p-cut" style="left:{min(disease_thresh_pct, 99.0):.1f}%;"></div>'
            f'</div>'
            f'<span class="p-val mono">{prob_pct:.2f}%</span>'
            f'</div>'
        )
    html += f'<div class="muted-note">Red vertical marker: {disease_thresh_pct:.1f}% calibrated detection cutoff.</div>'
    st.markdown(html, unsafe_allow_html=True)


models_by_seed, ckpt_status = load_ensemble_models(ENSEMBLE_SEEDS)
platt_ab = load_primary_platt_params()
loaded_count = sum(1 for s in ENSEMBLE_SEEDS if ckpt_status.get(s) == "loaded")
cal_label = "Platt" if platt_ab is not None else "TempScale"

# ==========================================
# 3. HEADER & SIDEBAR
# ==========================================
st.markdown(
    f"""
    <div class="ws-header">
        <div>
            <h1 class="ws-title">UnCXR Clinical Workstation</h1>
            <div class="ws-subtitle">7-class DenseNet-121 screening · Calibrated probability triage · Anatomical Grad-CAM</div>
        </div>
        <div class="ws-meta">
            <span>BACKBONE <strong>DenseNet-121</strong></span>
            <span>ENSEMBLE <strong>{loaded_count}/{len(ENSEMBLE_SEEDS)}</strong></span>
            <span>CALIBRATION <strong>{cal_label}</strong></span>
            <span>MC PASSES <strong>20</strong></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Triage & Display")
    disease_thresh_pct = st.slider(
        "Detection Threshold (%)",
        min_value=0.5,
        max_value=30.0,
        value=3.0,
        step=0.5,
        help="Probabilities at or above this threshold are flagged as detected; scans below all 7 are classified as Normal.",
    )
    high_gate_pct = st.slider(
        "Abstention Uncertainty Gate (%)",
        min_value=40.0,
        max_value=95.0,
        value=75.0,
        step=2.5,
        help="Flags high uncertainty and suppresses Grad-CAM unless overridden.",
    )
    cam_opacity_pct = st.slider(
        "Grad-CAM Opacity (%)",
        min_value=15,
        max_value=75,
        value=38,
        step=5,
    )
    suppress_air = st.checkbox("Thoracic & Border Masking", value=True)
    force_cam = st.checkbox("Override Uncertainty Gate", value=False)

    st.divider()
    with st.expander("Model Status"):
        for s in ENSEMBLE_SEEDS:
            st.caption(f"Seed {s}: `{ckpt_status.get(s, 'unknown')}`")
        st.caption(f"Temperature T: `{TEMP_SCALAR}`")

    st.caption("Research prototype. Not cleared for standalone clinical diagnosis.")

# ==========================================
# 4. UPLOAD & WORKFLOW
# ==========================================
uploaded_file = st.file_uploader(
    "Upload Frontal Chest Radiograph (PNG / JPG)",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is None:
    with st.container(border=True):
        st.markdown(
            """
            <div style="padding: 2.25rem 1.5rem; text-align: center;">
                <div style="font-size: 1rem; font-weight: 600; color: #e2e8f0;">No radiograph loaded</div>
                <div style="font-size: 0.85rem; color: #94a3b8; max-width: 560px; margin: 0.4rem auto 0 auto; line-height: 1.55;">
                    Upload a frontal chest X-ray to run calibrated 7-pathology screening, multi-method uncertainty estimation, and automated Grad-CAM localization.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    file_bytes = uploaded_file.getvalue()
    img_pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")

    with st.spinner("Running ensemble inference and uncertainty estimation..."):
        res = cached_analysis(file_bytes, False, models_by_seed, platt_ab)

    probs = res["cal_probs"]
    ts_pct = res["ts_unc_pct"]
    mc_pct = res["mc_unc_pct"]
    ens_pct = res["ens_unc_pct"]

    top_idx = int(np.argmax(probs)) if np.any(probs > 0) else 0
    top_prob_pct = float(probs[top_idx]) * 100.0
    is_normal = top_prob_pct < disease_thresh_pct
    cam_alpha = cam_opacity_pct / 100.0

    positive_findings = [
        (DISEASES[i], float(probs[i]) * 100.0)
        for i in np.argsort(probs)[::-1]
        if float(probs[i]) * 100.0 >= disease_thresh_pct
    ]

    primary_cam_model = models_by_seed.get(PRIMARY_SEED, next(iter(models_by_seed.values())))
    triage_label, triage_color, triage_note = classify_triage_tier(
        ts_pct, low_cutoff_pct=55.0, high_cutoff_pct=high_gate_pct
    )
    ood_shift = ens_pct >= OOD_ENS_PCT_THRESHOLD
    uq_explanation = describe_uncertainty_source(ts_pct, ens_pct)
    gate_blocks_cam = (not is_normal) and (triage_label == "High Uncertainty") and (not force_cam)

    # Top Summary: Verdict + Triage
    st.markdown('<div class="sec-label">Screening Verdict & Triage</div>', unsafe_allow_html=True)

    if is_normal:
        st.markdown(
            f"""
            <div class="verdict-box" style="--accent:{OK};">
                <div class="verdict-eyebrow">Stage 1 · Screening Result</div>
                <div class="verdict-headline">Normal — No Finding Above {disease_thresh_pct:.1f}%</div>
                <div class="verdict-desc">
                    All 7 calibrated probabilities sit below threshold. Peak sub-threshold signal:
                    <span class="mono">{DISEASES[top_idx]} ({top_prob_pct:.2f}%)</span>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        co_text = ""
        if len(positive_findings) > 1:
            co_list = ", ".join(f"{name} ({val:.2f}%)" for name, val in positive_findings[1:])
            co_text = f" · Co-occurring: {co_list}"
        st.markdown(
            f"""
            <div class="verdict-box" style="--accent:{ACCENT};">
                <div class="verdict-eyebrow">Stage 1 · Primary Finding ({top_prob_pct:.2f}%)</div>
                <div class="verdict-headline">{DISEASES[top_idx]}</div>
                <div class="verdict-desc">
                    Above {disease_thresh_pct:.1f}% detection threshold{co_text}.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    ood_color = WARN if ood_shift else OK
    ood_text = "OOD / SHIFT ELEVATED" if ood_shift else "IN-DISTRIBUTION"
    st.markdown(
        f"""
        <div class="triage-box" style="--c:{triage_color};">
            <div class="triage-left">
                <span class="status-dot"></span>
                <div>
                    <div class="triage-title">Stage 2 · {triage_label} — {triage_note}</div>
                    <div class="triage-sub">
                        Temp. Scaling <span class="mono">{ts_pct:.1f}%</span> ·
                        MC Dropout <span class="mono">{mc_pct:.1f}%</span> ·
                        Ensemble <span class="mono">{ens_pct:.1f}%</span> ·
                        Gate <span class="mono">{high_gate_pct:.1f}%</span> ·
                        {uq_explanation}
                    </div>
                </div>
            </div>
            <div class="ood-tag" style="--c:{ood_color};">{ood_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Tabs
    tab_diag, tab_uq, tab_flip, tab_bench = st.tabs([
        "Lightbox & Probabilities",
        "Uncertainty Methods",
        "Left-Right Audit",
        "Benchmarks & Export",
    ])

    with tab_diag:
        col_probs, col_scan, col_cam = st.columns([1.15, 1.0, 1.0], gap="medium")

        with col_probs:
            with st.container(border=True):
                st.markdown(
                    '<div class="card-head"><span>Calibrated Probabilities</span><span class="card-tag">7 PATHOLOGIES</span></div>',
                    unsafe_allow_html=True,
                )
                render_probability_bars(probs, disease_thresh_pct)

        with col_scan:
            with st.container(border=True):
                st.markdown(
                    '<div class="card-head"><span>Input Radiograph</span><span class="card-tag">224×224 RGB</span></div>',
                    unsafe_allow_html=True,
                )
                st.image(img_pil, caption=uploaded_file.name, use_container_width=True)

        with col_cam:
            with st.container(border=True):
                cam_target_label = "SUPPRESSED" if is_normal else DISEASES[top_idx].upper()
                st.markdown(
                    f'<div class="card-head"><span>Grad-CAM</span><span class="card-tag">{cam_target_label}</span></div>',
                    unsafe_allow_html=True,
                )
                if is_normal:
                    st.caption(f"No heatmap generated for Normal scan (all probabilities < {disease_thresh_pct:.1f}%).")
                elif gate_blocks_cam:
                    st.caption(
                        f"Heatmap gated at {ts_pct:.1f}% uncertainty (> {high_gate_pct:.1f}%). "
                        "Enable 'Override Uncertainty Gate' in the sidebar to view."
                    )
                else:
                    try:
                        overlay_uint8 = cached_gradcam_overlay(
                            file_bytes=file_bytes,
                            mirrored=False,
                            target_idx=top_idx,
                            suppress_air=suppress_air,
                            alpha=cam_alpha,
                            _cam_model=primary_cam_model,
                        )
                        st.image(
                            overlay_uint8,
                            caption=f"Target: {DISEASES[top_idx]} ({cam_opacity_pct}% blend)",
                            use_container_width=True,
                        )
                    except Exception as exc:
                        st.caption(f"Grad-CAM unavailable: {exc}")

    with tab_uq:
        st.caption(uq_explanation)
        g1, g2, g3 = st.columns(3, gap="medium")
        with g1:
            with st.container(border=True):
                st.metric("Temperature Scaling", f"{ts_pct:.1f}%", f"T = {TEMP_SCALAR}")
                st.caption("Predictive entropy across calibrated posteriors; drives triage gating.")
        with g2:
            with st.container(border=True):
                st.metric("MC Dropout (20 Passes)", f"{mc_pct:.1f}%", f"std {res['mc_raw_std']:.4f}")
                st.caption("Stochastic dropout spread on primary DenseNet-121 checkpoint.")
        with g3:
            with st.container(border=True):
                st.metric(
                    f"Deep Ensemble ({res['active_ensemble_count']} Seeds)",
                    f"{ens_pct:.1f}%",
                    f"std {res['ens_raw_std']:.4f}",
                )
                st.caption("Cross-seed disagreement; flags potential domain or OOD shift.")

    with tab_flip:
        st.caption(
            "Horizontally mirrors the input radiograph to evaluate spatial localization tracking alongside sensitivity to canonical thoracic asymmetry."
        )
        run_flip = st.toggle("Evaluate Left-Right Reversal", value=False)
        if run_flip:
            rev_pil = ImageOps.mirror(img_pil)
            rev_res = cached_analysis(file_bytes, True, models_by_seed, platt_ab)
            rev_probs = rev_res["cal_probs"]

            r1, r2, r3 = st.columns([0.95, 0.95, 1.4], gap="medium")
            with r1:
                with st.container(border=True):
                    st.markdown('<div class="card-head"><span>Original</span><span class="card-tag">CANONICAL</span></div>', unsafe_allow_html=True)
                    if is_normal or gate_blocks_cam:
                        st.image(img_pil, caption="Original orientation", use_container_width=True)
                    else:
                        orig_cam = cached_gradcam_overlay(
                            file_bytes=file_bytes,
                            mirrored=False,
                            target_idx=top_idx,
                            suppress_air=suppress_air,
                            alpha=cam_alpha,
                            _cam_model=primary_cam_model,
                        )
                        st.image(orig_cam, caption=f"Original · {DISEASES[top_idx]}", use_container_width=True)

            with r2:
                with st.container(border=True):
                    st.markdown('<div class="card-head"><span>Mirrored</span><span class="card-tag">L/R FLIPPED</span></div>', unsafe_allow_html=True)
                    if is_normal or gate_blocks_cam:
                        st.image(rev_pil, caption="Horizontally mirrored", use_container_width=True)
                    else:
                        rev_cam = cached_gradcam_overlay(
                            file_bytes=file_bytes,
                            mirrored=True,
                            target_idx=top_idx,
                            suppress_air=suppress_air,
                            alpha=cam_alpha,
                            _cam_model=primary_cam_model,
                        )
                        st.image(rev_cam, caption=f"Mirrored · {DISEASES[top_idx]}", use_container_width=True)

            with r3:
                with st.container(border=True):
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Temp. Scaling", f"{rev_res['ts_unc_pct']:.1f}%", f"{rev_res['ts_unc_pct'] - ts_pct:+.1f}%")
                    m2.metric("MC Dropout", f"{rev_res['mc_unc_pct']:.1f}%", f"{rev_res['mc_unc_pct'] - mc_pct:+.1f}%")
                    m3.metric("Ensemble", f"{rev_res['ens_unc_pct']:.1f}%", f"{rev_res['ens_unc_pct'] - ens_pct:+.1f}%")

                    delta_df = pd.DataFrame({
                        "Pathology": DISEASES,
                        "Original (%)": np.round(probs * 100, 2),
                        "Mirrored (%)": np.round(rev_probs * 100, 2),
                        "Delta": np.round((rev_probs - probs) * 100, 2),
                    }).sort_values("Original (%)", ascending=False)
                    st.dataframe(delta_df, hide_index=True, use_container_width=True)

    with tab_bench:
        st.caption("NIH ChestX-ray14 test set (25,596 scans; n = 697 bounding-box scans) and CheXpert OOD context.")
        b1, b2, b3 = st.columns(3, gap="medium")
        with b1:
            with st.container(border=True):
                st.metric("Grad-CAM IoU (100% Coverage)", "0.2404", "n = 697 boxed scans")
        with b2:
            with st.container(border=True):
                st.metric("Grad-CAM IoU (80% Coverage)", "0.2629", "+0.0225 selective gain")
        with b3:
            with st.container(border=True):
                st.metric("Expected Calibration Error", "0.0115", "from 0.3770 (Platt)", delta_color="normal")

        c_rel, c_cov = st.columns(2, gap="medium")
        with c_rel:
            with st.container(border=True):
                st.markdown('<div class="card-head"><span>Calibration Reliability</span><span class="card-tag">ECE 0.3770 → 0.0115</span></div>', unsafe_allow_html=True)
                rel_df = pd.DataFrame({
                    "Predicted Confidence": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
                    "Ideal": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
                    "Uncalibrated": [0.01, 0.03, 0.06, 0.10, 0.14, 0.19, 0.25, 0.32, 0.41, 0.52],
                    "Platt Calibrated": [0.048, 0.146, 0.244, 0.349, 0.443, 0.556, 0.648, 0.754, 0.842, 0.938],
                }).set_index("Predicted Confidence")
                st.line_chart(rel_df, height=220)

        with c_cov:
            with st.container(border=True):
                st.markdown('<div class="card-head"><span>Selective Coverage vs. IoU</span><span class="card-tag">LOCALIZATION</span></div>', unsafe_allow_html=True)
                cov_df = pd.DataFrame({
                    "Coverage": ["100%", "90%", "85%", "80%", "70%", "60%"],
                    "Mean IoU": [0.2404, 0.2512, 0.2578, 0.2629, 0.2695, 0.2748],
                }).set_index("Coverage")
                st.line_chart(cov_df, height=220)

        st.divider()
        report_payload = {
            "system": "UnCXR",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "input_file": uploaded_file.name,
            "stage_1_screening": {
                "verdict": "Normal" if is_normal else DISEASES[top_idx],
                "detection_threshold_pct": round(disease_thresh_pct, 2),
                "calibrated_probabilities_pct": {
                    DISEASES[i]: round(float(probs[i]) * 100.0, 3) for i in range(len(DISEASES))
                },
            },
            "stage_2_uncertainty_triage": {
                "triage_tier": triage_label,
                "abstention_gate_pct": round(high_gate_pct, 2),
                "temperature_scaling_pct": round(ts_pct, 2),
                "mc_dropout_20pass_pct": round(mc_pct, 2),
                "deep_ensemble_3model_pct": round(ens_pct, 2),
                "ood_shift_flag": bool(ood_shift),
                "summary": uq_explanation,
            },
        }
        st.download_button(
            label="Export Triage Report (JSON)",
            data=json.dumps(report_payload, indent=2),
            file_name=f"uncxr_{Path(uploaded_file.name).stem}.json",
            mime="application/json",
        )
