import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import urllib.request

import altair as alt
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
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

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_image_data_uri(filename: str) -> str:
    candidates = [
        BASE_DIR / "assets" / filename,
        BASE_DIR / "app" / filename,
        BASE_DIR / filename,
    ]
    for p in candidates:
        if p.exists():
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    return ""


BG_LIGHTBOX_URI = _load_image_data_uri("radiology_bg.jpg")
BG_FILM_URI = _load_image_data_uri("radiology_hold.jpg") or BG_LIGHTBOX_URI

HEADER_BG_CSS = (
    f"""
    background-image:
        linear-gradient(95deg, rgba(16, 15, 18, 0.93) 0%, rgba(24, 21, 26, 0.84) 55%, rgba(16, 15, 18, 0.78) 100%),
        url("{BG_LIGHTBOX_URI}");
    background-size: cover;
    background-position: right center;
    """
    if BG_LIGHTBOX_URI
    else "background: linear-gradient(135deg, #141317 0%, #1e1b22 55%, #27222c 100%);"
)

EMPTY_CARD_BG_CSS = (
    f"""
    background-image:
        linear-gradient(180deg, rgba(16, 15, 18, 0.88) 0%, rgba(16, 15, 18, 0.94) 100%),
        url("{BG_FILM_URI}");
    background-size: cover;
    background-position: center 25%;
    """
    if BG_FILM_URI
    else "background: rgba(24, 21, 26, 0.90);"
)

# Soft, cohesive reading-room palette for gauges & UI accents
PERIWINKLE = "#93c5fd"
LAVENDER = "#c4b5fd"
STONE = "#d6c7b2"
SILVER = "#cbd5e1"
IVORY = "#f8fafc"
SLATE_MUTED = "#94a3b8"

# Distinct visible chart colors
CHART_BLUE = "#38bdf8"
CHART_GOLD = "#fbbf24"
CHART_VIOLET = "#c084fc"
CHART_SLATE = "#94a3b8"

# Triage semantic accents
TRIAGE_LOW = "#6ee7b7"
TRIAGE_MED = "#fcd34d"
TRIAGE_HIGH = "#fca5a5"

st.markdown(
    f"""
    <style>
    /* Global Times New Roman while preserving Material Icons so icon glyphs never render as raw text */
    html, body,
    [data-testid="stAppViewContainer"] :not([data-testid="stIconMaterial"]):not(.material-icons):not(.material-symbols-rounded):not(.material-symbols-outlined),
    [data-testid="stSidebar"] :not([data-testid="stIconMaterial"]):not(.material-icons):not(.material-symbols-rounded):not(.material-symbols-outlined),
    [data-testid="stHeader"] :not([data-testid="stIconMaterial"]):not(.material-icons):not(.material-symbols-rounded):not(.material-symbols-outlined),
    [data-testid="stMetricValue"], [data-testid="stMetricDelta"], [data-testid="stMetricLabel"],
    [data-testid="stDataFrame"], [data-testid="stDataFrame"] *,
    .stVegaLiteChart, .stVegaLiteChart *, svg text,
    button, input, select, textarea, code, pre, p, h1, h2, h3, h4, h5, h6, label {{
        font-family: "Times New Roman", Times, Georgia, serif !important;
        font-variant-numeric: tabular-nums;
    }}

    /* Ensure Material Icons retain their icon font */
    [data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded, .material-symbols-outlined {{
        font-family: "Material Symbols Rounded", "Material Icons", sans-serif !important;
    }}

    html, body {{
        scroll-behavior: smooth;
    }}

    /* Clean neutral silver-slate sliders, checkboxes, and radio controls */
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
        background-color: rgba(203, 213, 225, 0.22) !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {{
        background-color: {SILVER} !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
        background-color: {IVORY} !important;
        border: 2px solid {SILVER} !important;
        box-shadow: 0 0 0 2px rgba(203, 213, 225, 0.22) !important;
    }}
    [data-testid="stSlider"] [data-testid="stThumbValue"],
    [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stSlider"] [data-testid="stTickBarMax"] {{
        color: {IVORY} !important;
    }}

    [data-testid="stCheckbox"] label span:first-child {{
        border-color: {SILVER} !important;
    }}
    [data-testid="stCheckbox"] input:checked + div,
    [data-testid="stCheckbox"] [aria-checked="true"] {{
        background-color: {SILVER} !important;
        border-color: {SILVER} !important;
    }}
    [data-testid="stCheckbox"] [aria-checked="true"] svg {{
        fill: #111013 !important;
        color: #111013 !important;
    }}

    [data-testid="stRadio"] [role="radiogroup"] [aria-checked="true"] > div:first-child {{
        border-color: {PERIWINKLE} !important;
        background-color: {PERIWINKLE} !important;
    }}

    /* Neutral frosted-slate active tab styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: var(--secondary-background-color);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(203, 213, 225, 0.16);
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px;
        padding: 8px 14px;
        font-weight: 700;
        font-size: 0.94rem;
        color: {SLATE_MUTED} !important;
        background: transparent !important;
        border: 1px solid transparent !important;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: {IVORY} !important;
        background: rgba(255, 255, 255, 0.05) !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        background-color: {PERIWINKLE} !important;
        height: 2px !important;
    }}
    .stTabs [data-baseweb="tab-border"] {{
        background-color: rgba(203, 213, 225, 0.14) !important;
    }}
    .stTabs [aria-selected="true"],
    .stTabs [aria-selected="true"] p,
    .stTabs [aria-selected="true"] span {{
        background: rgba(255, 255, 255, 0.07) !important;
        border-color: rgba(203, 213, 225, 0.24) !important;
        color: {IVORY} !important;
    }}

    .block-container {{
        padding-top: 1.35rem;
        padding-bottom: 3rem;
        max-width: 1340px;
    }}

    @keyframes slideFadeIn {{
        0% {{ opacity: 0; transform: translateY(12px); }}
        100% {{ opacity: 1; transform: translateY(0); }}
    }}

    @keyframes barGrow {{
        from {{ width: 0%; }}
    }}

    @keyframes gaugeDraw {{
        from {{ stroke-dashoffset: 251.2; }}
    }}

    @keyframes pulseLow {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(110, 231, 183, 0.40); }}
        50% {{ box-shadow: 0 0 0 7px rgba(110, 231, 183, 0); }}
    }}

    @keyframes pulseMed {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(252, 211, 77, 0.40); }}
        50% {{ box-shadow: 0 0 0 7px rgba(252, 211, 77, 0); }}
    }}

    @keyframes pulseHigh {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(252, 165, 165, 0.40); }}
        50% {{ box-shadow: 0 0 0 7px rgba(252, 165, 165, 0); }}
    }}

    .anim-1 {{ animation: slideFadeIn 0.40s cubic-bezier(0.16, 1, 0.3, 1) forwards; }}
    .anim-2 {{ animation: slideFadeIn 0.55s cubic-bezier(0.16, 1, 0.3, 1) forwards; }}
    .anim-3 {{ animation: slideFadeIn 0.70s cubic-bezier(0.16, 1, 0.3, 1) forwards; }}

    .pacs-header {{
        {HEADER_BG_CSS}
        border: 1px solid rgba(203, 213, 225, 0.20);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 18px 40px -15px rgba(0, 0, 0, 0.65);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }}
    .pacs-badge {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(203, 213, 225, 0.10);
        border: 1px solid rgba(203, 213, 225, 0.26);
        color: {IVORY};
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }}
    .pacs-title {{
        color: {IVORY} !important;
        font-size: 1.95rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.01em;
        margin: 8px 0 4px 0 !important;
    }}
    .pacs-sub {{
        color: {SILVER} !important;
        font-size: 0.98rem !important;
        margin: 0 !important;
    }}
    .pacs-status-cluster {{
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
    }}
    .pacs-chip {{
        background: rgba(16, 15, 18, 0.84);
        border: 1px solid rgba(203, 213, 225, 0.18);
        border-radius: 12px;
        padding: 8px 14px;
        text-align: left;
    }}
    .pacs-chip-label {{
        font-size: 0.72rem;
        color: {SLATE_MUTED};
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 700;
    }}
    .pacs-chip-val {{
        font-size: 0.90rem;
        color: {IVORY};
        font-weight: 700;
    }}

    .empty-hero {{
        {EMPTY_CARD_BG_CSS}
        border-radius: 14px;
        text-align: center;
        padding: 3.1rem 1.5rem;
    }}

    .step-header {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 0.45rem 0 0.65rem 0;
    }}
    .step-num {{
        background: rgba(203, 213, 225, 0.12);
        border: 1px solid rgba(203, 213, 225, 0.28);
        color: {IVORY};
        font-size: 0.75rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }}
    .step-label {{
        font-size: 0.92rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: {SILVER};
    }}

    .verdict-card {{
        border-radius: 16px;
        padding: 1.35rem 1.65rem;
        margin-bottom: 1.15rem;
        border: 1px solid;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
        box-shadow: 0 12px 28px -10px rgba(0, 0, 0, 0.35);
    }}
    .verdict-normal {{
        background: linear-gradient(135deg, rgba(110, 231, 183, 0.10), rgba(147, 197, 253, 0.04));
        border-color: rgba(110, 231, 183, 0.34);
    }}
    .verdict-positive {{
        background: linear-gradient(135deg, rgba(252, 165, 165, 0.11), rgba(196, 181, 253, 0.05));
        border-color: rgba(252, 165, 165, 0.34);
    }}
    .verdict-kicker {{
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {SILVER};
    }}
    .verdict-main {{
        font-size: 1.62rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin: 3px 0 4px 0;
        color: {IVORY};
    }}
    .verdict-sub {{
        font-size: 0.96rem;
        color: {SILVER};
    }}
    .verdict-score-pill {{
        padding: 10px 18px;
        border-radius: 14px;
        text-align: center;
        border: 1px solid rgba(203, 213, 225, 0.22);
        background: rgba(16, 15, 18, 0.85);
    }}

    .triage-strip {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        padding: 0.95rem 1.35rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        border: 1px solid;
    }}
    .triage-low {{
        background: rgba(110, 231, 183, 0.08);
        border-color: rgba(110, 231, 183, 0.30);
    }}
    .triage-med {{
        background: rgba(252, 211, 77, 0.09);
        border-color: rgba(252, 211, 77, 0.32);
    }}
    .triage-high {{
        background: rgba(252, 165, 165, 0.09);
        border-color: rgba(252, 165, 165, 0.34);
    }}
    .beacon {{
        width: 11px;
        height: 11px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 12px;
        flex-shrink: 0;
    }}
    .beacon-green {{ background: {TRIAGE_LOW}; animation: pulseLow 2s infinite; }}
    .beacon-amber {{ background: {TRIAGE_MED}; animation: pulseMed 1.8s infinite; }}
    .beacon-red   {{ background: {TRIAGE_HIGH}; animation: pulseHigh 1.5s infinite; }}

    .ood-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        border-radius: 16px !important;
        border-color: rgba(203, 213, 225, 0.16) !important;
        background: var(--secondary-background-color);
        transition: border-color 0.22s ease, box-shadow 0.22s ease;
    }}
    [data-testid="stVerticalBlockBorderWrapper"]:hover {{
        border-color: rgba(203, 213, 225, 0.34) !important;
        box-shadow: 0 14px 30px -12px rgba(0, 0, 0, 0.35);
    }}

    .panel-title {{
        font-size: 1.02rem;
        font-weight: 700;
        margin-bottom: 0.65rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}

    .prob-item {{
        margin-bottom: 0.82rem;
    }}
    .prob-meta {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.94rem;
        margin-bottom: 5px;
    }}
    .prob-bar-bg {{
        position: relative;
        width: 100%;
        height: 9px;
        background: rgba(203, 213, 225, 0.12);
        border-radius: 999px;
    }}
    .prob-bar-fill {{
        height: 100%;
        border-radius: 999px;
        animation: barGrow 0.85s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }}
    .prob-cutoff {{
        position: absolute;
        top: -3px;
        bottom: -3px;
        width: 2px;
        background: {PERIWINKLE};
        border-radius: 2px;
    }}

    .gauge-card {{
        background: var(--secondary-background-color);
        border: 1px solid rgba(203, 213, 225, 0.16);
        border-radius: 16px;
        padding: 1.3rem 1.35rem;
        text-align: center;
        transition: transform 0.22s ease, border-color 0.22s ease;
    }}
    .gauge-card:hover {{
        transform: translateY(-4px);
        border-color: {PERIWINKLE};
    }}
    .gauge-badge {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-bottom: 0.75rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. CONSTANTS & MODEL LOADING
# ==========================================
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


def load_and_validate_image(file_bytes: bytes, allow_non_xray_bypass: bool = False):
    """
    Validates file integrity, dimensions, aspect ratio, and radiograph appearance.
    Returns (pil_image_or_None, is_valid, reason_message).
    """
    if not file_bytes:
        return None, False, "Uploaded file is empty (0 bytes)."

    try:
        with Image.open(io.BytesIO(file_bytes)) as check_img:
            check_img.verify()
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, False, f"Corrupted or unreadable image file ({exc})."

    w, h = pil_img.size
    if min(w, h) < 64:
        return (
            pil_img,
            False,
            f"Image resolution too small ({w}×{h} px); minimum required dimension is 64×64 px.",
        )

    aspect_ratio = max(w, h) / float(max(min(w, h), 1))
    if aspect_ratio > 3.2:
        return (
            pil_img,
            False,
            f"Extreme aspect ratio ({aspect_ratio:.1f}:1); chest radiographs are near-square/standard frontal frames.",
        )

    if allow_non_xray_bypass:
        return pil_img, True, "Bypass enabled for non-radiograph inspection."

    arr = np.asarray(pil_img.resize((224, 224)), dtype=np.float32) / 255.0
    gray = np.mean(arr, axis=2)

    max_c = np.max(arr, axis=2)
    min_c = np.min(arr, axis=2)
    sat = np.where(max_c > 1e-5, (max_c - min_c) / np.maximum(max_c, 1e-5), 0.0)
    high_sat_ratio = float(np.mean(sat > 0.25))

    bright_white_ratio = float(np.mean(gray > 0.88))

    gray_u8 = np.uint8(gray * 255.0)
    edges = cv2.Canny(gray_u8, 60, 160)
    edge_ratio = float(np.mean(edges > 0))

    if bright_white_ratio > 0.42:
        return (
            pil_img,
            False,
            f"Excessive bright/white surface ({bright_white_ratio * 100:.1f}% > 0.88 luminance), typical of documents or ID cards rather than a chest radiograph.",
        )
    if high_sat_ratio > 0.14:
        return (
            pil_img,
            False,
            f"High color saturation ({high_sat_ratio * 100:.1f}% chromatic pixels); frontal chest radiographs are monochrome/grayscale.",
        )
    if edge_ratio > 0.22 and bright_white_ratio > 0.20:
        return (
            pil_img,
            False,
            f"High fine-edge/text density ({edge_ratio * 100:.1f}%) over a light background.",
        )

    return pil_img, True, "Passed input & radiograph pre-screen."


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


def describe_uncertainty_source(ts_pct: float, ens_pct: float) -> str:
    if ens_pct >= OOD_ENS_PCT_THRESHOLD and ts_pct >= 70.0:
        return "Combined Aleatoric & Epistemic Spike — Overlapping thoracic opacities with elevated inter-seed model disagreement (possible OOD / atypical presentation)."
    elif ens_pct >= OOD_ENS_PCT_THRESHOLD:
        return "Epistemic Disagreement Dominant — Independent ensemble checkpoints diverge significantly; scan may exhibit out-of-distribution exposure or acquisition shift."
    elif ts_pct >= 70.0:
        return "Aleatoric Ambiguity Dominant — High calibrated predictive entropy across correlated pathologies (e.g., Effusion / Consolidation / Atelectasis overlap)."
    return "Low Aleatoric & Epistemic Variance — Consistent cross-seed agreement and sharp calibrated posterior distribution."


def render_probability_bars(probs: np.ndarray, disease_thresh_pct: float):
    paired = sorted(zip(DISEASES, probs), key=lambda x: x[1], reverse=True)
    html = ""
    for disease, p in paired:
        prob_pct = float(p) * 100.0
        bar_w = min(max(prob_pct, 1.5), 100.0)
        is_pos = prob_pct >= disease_thresh_pct
        bar_grad = (
            f"linear-gradient(90deg, #60a5fa, {PERIWINKLE})"
            if is_pos
            else "linear-gradient(90deg, #334155, #475569)"
        )
        badge = (
            f"<span style='background:rgba(147,197,253,0.14); color:{PERIWINKLE}; border:1px solid rgba(147,197,253,0.34); "
            "padding:1px 7px; border-radius:999px; font-size:0.70rem; font-weight:700; margin-left:6px;'>DETECTED</span>"
            if is_pos
            else ""
        )
        weight = "700" if is_pos else "500"
        html += f"""
        <div class="prob-item">
            <div class="prob-meta">
                <span style="font-weight:{weight};">{disease}{badge}</span>
                <span style="font-weight:700;">{prob_pct:.2f}%</span>
            </div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{bar_w:.1f}%; background:{bar_grad};"></div>
                <div class="prob-cutoff" style="left:{min(disease_thresh_pct, 99.0):.1f}%;" title="Threshold: {disease_thresh_pct:.1f}%"></div>
            </div>
        </div>
        """
    html += (
        f"<div style='font-size:0.82rem; opacity:0.82; margin-top:8px;'>"
        f"Marker indicates the <b>{disease_thresh_pct:.1f}%</b> clinical detection cutoff.</div>"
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
    circumference = 251.2
    clamped = min(max(pct, 0.0), 100.0)
    offset = circumference * (1.0 - clamped / 100.0)
    st.markdown(
        f"""
        <div class="gauge-card {anim_cls}">
            <span class="gauge-badge" style="background:{pill_bg}; color:{pill_fg};">{rank_label}</span>
            <div style="font-size:0.86rem; font-weight:700; letter-spacing:0.05em; text-transform:uppercase; opacity:0.85; margin-bottom:8px;">
                {title}
            </div>
            <svg width="116" height="116" viewBox="0 0 100 100" style="display:block; margin:0 auto 8px auto;">
                <circle cx="50" cy="50" r="40" fill="none" stroke="rgba(203,213,225,0.14)" stroke-width="9" />
                <circle cx="50" cy="50" r="40" fill="none" stroke="{accent_hex}" stroke-width="9"
                        stroke-linecap="round"
                        stroke-dasharray="{circumference}"
                        stroke-dashoffset="{offset:.1f}"
                        transform="rotate(-90 50 50)"
                        style="animation: gaugeDraw 0.9s ease-out forwards;" />
                <text x="50" y="54" text-anchor="middle" fill="currentColor"
                      font-family="Times New Roman, Times, Georgia, serif" font-size="18" font-weight="800">
                    {pct:.1f}%
                </text>
            </svg>
            <div style="font-size:0.88rem; opacity:0.85;">{subtitle}</div>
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
        min_value=0.5,
        max_value=30.0,
        value=3.0,
        step=0.5,
        help="Calibrated NIH ChestX-ray14 probabilities reflect true prevalence; scans below this cutoff are classified as Normal.",
    )
    high_gate_pct = st.slider(
        "Uncertainty Abstention Gate (%)",
        min_value=40.0,
        max_value=95.0,
        value=75.0,
        step=2.5,
        help="Suppresses Grad-CAM heatmap when Temperature-Scaled predictive uncertainty exceeds this cutoff.",
    )
    cam_opacity_pct = st.slider(
        "Grad-CAM Overlay Opacity (%)",
        min_value=15,
        max_value=75,
        value=38,
        step=5,
        help="Adjusts saliency heatmap transparency over the underlying thoracic anatomy.",
    )
    suppress_air = st.checkbox(
        "Anatomical Thoracic & Border Masking",
        value=True,
        help="Removes DenseNet 7×7 zero-padding border artifacts and sub-diaphragmatic corner activations.",
    )
    force_cam = st.checkbox(
        "Override High-Uncertainty Heatmap Gate",
        value=False,
        help="Force-display Grad-CAM on positive scans even when uncertainty exceeds the abstention gate.",
    )
    bypass_xray_guard = st.checkbox(
        "Bypass Non-Radiograph Guard",
        value=False,
        help="Allow non-radiograph or document-like images through Stage 1/Stage 2 analysis.",
    )

# ==========================================
# 4. RADIOGRAPH UPLOAD & SEQUENTIAL WORKFLOW
# ==========================================
uploaded_file = st.file_uploader(
    "Upload Frontal Chest Radiograph (PA / AP · PNG / JPG)",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is None:
    with st.container(border=True):
        st.markdown(
            """
            <div class="empty-hero anim-2">
                <div style="font-size:2.2rem; margin-bottom:0.5rem;">🩻</div>
                <div style="font-size:1.25rem; font-weight:700; margin-bottom:0.4rem;">Awaiting Chest Radiograph</div>
                <div style="opacity:0.88; max-width:600px; margin:0 auto; font-size:0.98rem; line-height:1.55;">
                    Upload a frontal (PA or AP) chest X-ray above to initiate the two-stage clinical pipeline:<br>
                    <b>Stage 1:</b> Predict Per-Class Platt calibrated probabilities & classify the Major Finding (or <b>Normal</b> if below cutoff).<br>
                    <b>Stage 2:</b> Evaluate Temperature Scaling, 20-pass MC Dropout, 3-Model Ensemble uncertainty & automated Grad-CAM.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    file_bytes = uploaded_file.getvalue()
    img_pil, is_valid_xray, guard_reason = load_and_validate_image(
        file_bytes, allow_non_xray_bypass=bypass_xray_guard
    )

    if not is_valid_xray:
        st.error(
            f"**Input Rejected by Validation Guard:** {guard_reason} "
            "Please upload a valid frontal (PA/AP) chest X-ray, or enable **Bypass Non-Radiograph Guard** in the sidebar to override."
        )
        if img_pil is not None:
            st.image(img_pil, caption=f"Rejected: {uploaded_file.name}", width=320)
        st.stop()

    with st.status("Stage 1: Predicting calibrated pathology probabilities → Stage 2: Evaluating uncertainty & Grad-CAM...", expanded=False) as status:
        res = cached_analysis(file_bytes, False, models_by_seed, platt_ab)
        probs = res["cal_probs"]
        ts_pct = res["ts_unc_pct"]
        mc_pct = res["mc_unc_pct"]
        ens_pct = res["ens_unc_pct"]
        status.update(label="Workstation analysis complete", state="complete")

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
                    <div class="verdict-kicker" style="color:{TRIAGE_LOW};">Primary Screening Verdict</div>
                    <div class="verdict-main" style="color:{TRIAGE_LOW};">NORMAL — No Significant Pathology Detected</div>
                    <div class="verdict-sub">
                        All 7 calibrated pathology probabilities fall below the <b>{disease_thresh_pct:.1f}%</b> detection threshold
                        (highest sub-threshold signal: <b>{DISEASES[top_idx]}</b> at <b>{top_prob_pct:.2f}%</b>).
                    </div>
                </div>
                <div class="verdict-score-pill">
                    <div style="font-size:0.70rem; color:{SLATE_MUTED}; text-transform:uppercase;">Peak Signal</div>
                    <div style="font-size:1.25rem; font-weight:800; color:{TRIAGE_LOW};">{top_prob_pct:.2f}%</div>
                    <div style="font-size:0.74rem; color:{SILVER};">Cutoff: {disease_thresh_pct:.1f}%</div>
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
                    <div class="verdict-kicker" style="color:{TRIAGE_HIGH};">Major Diagnostic Finding</div>
                    <div class="verdict-main" style="color:{IVORY};">{DISEASES[top_idx].upper()}</div>
                    <div class="verdict-sub">
                        Exceeds the <b>{disease_thresh_pct:.1f}%</b> clinical detection threshold{co_str}
                    </div>
                </div>
                <div class="verdict-score-pill">
                    <div style="font-size:0.70rem; color:{SLATE_MUTED}; text-transform:uppercase;">Calibrated Prob.</div>
                    <div style="font-size:1.35rem; font-weight:800; color:{TRIAGE_HIGH};">{top_prob_pct:.2f}%</div>
                    <div style="font-size:0.74rem; color:{SILVER};">Cutoff: {disease_thresh_pct:.1f}%</div>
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
    ood_shift = ens_pct >= OOD_ENS_PCT_THRESHOLD
    ood_badge_html = (
        f'<span class="ood-pill" style="background:rgba(252,165,165,0.14); color:{TRIAGE_HIGH}; border:1px solid rgba(252,165,165,0.36);">'
        '⚠ ELEVATED EPISTEMIC / OOD SHIFT</span>'
        if ood_shift
        else f'<span class="ood-pill" style="background:rgba(110,231,183,0.12); color:{TRIAGE_LOW}; border:1px solid rgba(110,231,183,0.32);">'
        '✓ IN-DISTRIBUTION CONSISTENT</span>'
    )
    uq_explanation = describe_uncertainty_source(ts_pct, ens_pct)

    st.markdown(
        f"""
        <div class="triage-strip {banner_cls} anim-2">
            <div style="display:flex; align-items:center; flex:1; min-width:280px;">
                <span class="beacon {beacon_cls}"></span>
                <div>
                    <div style="font-weight:700; font-size:1.02rem;">{title_msg}</div>
                    <div style="font-size:0.90rem; opacity:0.90; margin-top:2px;">
                        Temp. Scaling: <b>{ts_pct:.1f}%</b> &nbsp;•&nbsp;
                        MC Dropout: <b>{mc_pct:.1f}%</b> &nbsp;•&nbsp;
                        Deep Ensemble: <b>{ens_pct:.1f}%</b> &nbsp;•&nbsp;
                        Abstention Gate: <b>{high_gate_pct:.1f}%</b>
                    </div>
                    <div style="font-size:0.88rem; opacity:0.82; margin-top:4px;">{uq_explanation}</div>
                </div>
            </div>
            <div>{ood_badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_diag, tab_uq, tab_flip, tab_paired, tab_bench = st.tabs([
        "🩻 Probabilities & Lightbox",
        "📊 Uncertainty Gauges (3x)",
        "🔄 Left-Right Reversal Audit",
        "⚖️ Paired View Comparison (AP/PA)",
        "📈 Study Benchmarks",
    ])

    # ==========================================
    # TAB 1: CALIBRATED PROBABILITIES & RADIOGRAPH LIGHTBOX
    # ==========================================
    with tab_diag:
        col_probs, col_scan, col_cam = st.columns([1.15, 1.0, 1.0], gap="medium")

        with col_probs:
            with st.container(border=True):
                st.markdown('<div class="panel-title"><span>Calibrated Disease Probabilities</span><span style="font-size:0.78rem; opacity:0.75;">PLATT SCALED</span></div>', unsafe_allow_html=True)
                render_probability_bars(probs, disease_thresh_pct)

        with col_scan:
            with st.container(border=True):
                st.markdown('<div class="panel-title"><span>Input Radiograph</span><span style="font-size:0.78rem; opacity:0.75;">224×224</span></div>', unsafe_allow_html=True)
                st.image(img_pil, caption=uploaded_file.name, use_container_width=True)

        with col_cam:
            with st.container(border=True):
                cam_badge = "NONE (NORMAL)" if is_normal else DISEASES[top_idx].upper()
                badge_color = TRIAGE_LOW if is_normal else PERIWINKLE
                st.markdown(
                    f'<div class="panel-title"><span>Grad-CAM Saliency</span>'
                    f'<span style="font-size:0.78rem; color:{badge_color};">{cam_badge}</span></div>',
                    unsafe_allow_html=True,
                )

                if is_normal:
                    st.info(
                        f"No pathology heatmap generated — scan classified as **Normal** "
                        f"(all 7 calibrated probabilities < {disease_thresh_pct:.1f}% threshold)."
                    )
                elif badge == "High Uncertainty" and not force_cam:
                    st.warning(
                        f"Heatmap suppressed due to High Uncertainty ({ts_pct:.1f}% > {high_gate_pct:.1f}% gate). "
                        "Enable 'Override High-Uncertainty Heatmap Gate' in the sidebar to inspect."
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
                            caption=f"Anatomical Saliency ({DISEASES[top_idx]})",
                            use_container_width=True,
                        )
                    except Exception as exc:
                        st.info(f"Grad-CAM overlay unavailable: {exc}")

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
                accent_hex=PERIWINKLE,
                pill_bg="rgba(147, 197, 253, 0.14)",
                pill_fg=PERIWINKLE,
                anim_cls="anim-1",
            )

        with g2:
            render_radial_gauge_card(
                title="MC Dropout (20 Passes)",
                rank_label="RANK #2 • AUPRC 0.4415",
                pct=mc_pct,
                subtitle=f"Epistemic Std: {res['mc_raw_std']:.4f}",
                accent_hex=LAVENDER,
                pill_bg="rgba(196, 181, 253, 0.14)",
                pill_fg=LAVENDER,
                anim_cls="anim-2",
            )

        with g3:
            render_radial_gauge_card(
                title=f"Deep Ensemble ({res['active_ensemble_count']} Models)",
                rank_label="RANK #3 • AUPRC 0.3945",
                pct=ens_pct,
                subtitle=f"Ensemble Std: {res['ens_raw_std']:.4f}",
                accent_hex=STONE,
                pill_bg="rgba(214, 199, 178, 0.14)",
                pill_fg=STONE,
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
        rev_res = cached_analysis(file_bytes, True, models_by_seed, platt_ab)
        rev_probs = rev_res["cal_probs"]

        r1, r2, r3 = st.columns([0.95, 0.95, 1.4], gap="medium")
        with r1:
            with st.container(border=True):
                title_left = "Original Radiograph" if is_normal else "Original Grad-CAM"
                st.markdown(f'<div class="panel-title"><span>{title_left}</span><span style="font-size:0.76rem; color:{SILVER};">CANONICAL</span></div>', unsafe_allow_html=True)
                if is_normal:
                    st.image(img_pil, caption="Original Orientation (Normal Scan)", use_container_width=True)
                else:
                    try:
                        orig_overlay = cached_gradcam_overlay(
                            file_bytes=file_bytes,
                            mirrored=False,
                            target_idx=top_idx,
                            suppress_air=suppress_air,
                            alpha=cam_alpha,
                            _cam_model=primary_cam_model,
                        )
                        st.image(orig_overlay, caption=f"Original ({DISEASES[top_idx]})", use_container_width=True)
                    except Exception as exc:
                        st.info(f"Unavailable: {exc}")

        with r2:
            with st.container(border=True):
                title_right = "Mirrored Radiograph" if is_normal else "Mirrored Grad-CAM"
                st.markdown(f'<div class="panel-title"><span>{title_right}</span><span style="font-size:0.76rem; color:{PERIWINKLE};">L/R FLIPPED</span></div>', unsafe_allow_html=True)
                if is_normal:
                    st.image(rev_pil, caption="Reversed L/R Orientation (Normal Scan)", use_container_width=True)
                else:
                    try:
                        rev_overlay = cached_gradcam_overlay(
                            file_bytes=file_bytes,
                            mirrored=True,
                            target_idx=top_idx,
                            suppress_air=suppress_air,
                            alpha=cam_alpha,
                            _cam_model=primary_cam_model,
                        )
                        st.image(rev_overlay, caption=f"Reversed L/R ({DISEASES[top_idx]})", use_container_width=True)
                    except Exception as exc:
                        st.info(f"Unavailable: {exc}")

        with r3:
            with st.container(border=True):
                m1, m2, m3 = st.columns(3)
                m1.metric("Temp. Scaling", f"{rev_res['ts_unc_pct']:.1f}%", f"{rev_res['ts_unc_pct'] - ts_pct:+.1f}%", delta_color="normal")
                m2.metric("MC Dropout", f"{rev_res['mc_unc_pct']:.1f}%", f"{rev_res['mc_unc_pct'] - mc_pct:+.1f}%", delta_color="normal")
                m3.metric("Ensemble", f"{rev_res['ens_unc_pct']:.1f}%", f"{rev_res['ens_unc_pct'] - ens_pct:+.1f}%", delta_color="normal")

                delta_df = pd.DataFrame({
                    "Pathology": DISEASES,
                    "Original (%)": np.round(probs * 100, 2),
                    "Reversed (%)": np.round(rev_probs * 100, 2),
                    "Shift (Δ%)": np.round((rev_probs - probs) * 100, 2),
                }).sort_values("Original (%)", ascending=False)
                st.dataframe(delta_df, hide_index=True, use_container_width=True)

    # ==========================================
    # TAB 4: PAIRED VIEW COMPARISON (FRONT AP vs. BACK PA OF SAME PERSON)
    # ==========================================
    paired_export_block = None
    with tab_paired:
        st.markdown("#### Same-Subject Opposite Projection Comparison (Front AP vs. Back PA)")
        st.caption(
            "Compare a front-of-chest (AP) radiograph against a back/posterior (PA) radiograph of the same person "
            "to inspect projection shift (Δ%) and orientation Difference-in-Difference (ΔΔ%)."
        )

        with st.container(border=True):
            compare_choice = st.radio(
                "Do you want to compare the opposite projection (Front AP / Back PA) of the same person?",
                options=[
                    "No — keep single-view analysis only",
                    "Yes — upload the opposite-side radiograph of the same person",
                ],
                index=0,
                horizontal=True,
            )

        if compare_choice.startswith("Yes"):
            c_view1, c_view2 = st.columns(2, gap="medium")
            with c_view1:
                primary_view_tag = st.selectbox(
                    "Current Uploaded Scan Projection",
                    options=["Front (AP — Anterior-Posterior)", "Back (PA — Posterior-Anterior)"],
                    index=0,
                )
            with c_view2:
                paired_view_tag = (
                    "Back (PA — Posterior-Anterior)"
                    if primary_view_tag.startswith("Front")
                    else "Front (AP — Anterior-Posterior)"
                )
                st.text_input(
                    "Paired Opposite Scan Projection",
                    value=paired_view_tag,
                    disabled=True,
                )

            paired_file = st.file_uploader(
                f"Upload {paired_view_tag} Radiograph of Same Person (PNG / JPG)",
                type=["png", "jpg", "jpeg"],
                key="paired_opposite_view_uploader",
            )

            if paired_file is None:
                st.info(
                    f"Upload the **{paired_view_tag}** scan of the same subject above to compute per-pathology "
                    "projection differences (Δ%) and Difference-in-Difference (ΔΔ%)."
                )
            else:
                paired_bytes = paired_file.getvalue()
                paired_pil, valid_paired, paired_reason = load_and_validate_image(
                    paired_bytes, allow_non_xray_bypass=bypass_xray_guard
                )

                if not valid_paired:
                    st.error(
                        f"**Paired Input Rejected by Validation Guard:** {paired_reason} "
                        "Please upload a valid frontal chest X-ray for the opposite view."
                    )
                    if paired_pil is not None:
                        st.image(paired_pil, caption=f"Rejected: {paired_file.name}", width=320)
                else:
                    paired_res = cached_analysis(paired_bytes, False, models_by_seed, platt_ab)
                    paired_rev_res = cached_analysis(paired_bytes, True, models_by_seed, platt_ab)

                    p_probs = paired_res["cal_probs"]
                    p_ts = paired_res["ts_unc_pct"]
                    p_mc = paired_res["mc_unc_pct"]
                    p_ens = paired_res["ens_unc_pct"]

                    diff_probs_pct = (p_probs - probs) * 100.0
                    shift_v1_pct = (rev_probs - probs) * 100.0
                    shift_v2_pct = (paired_rev_res["cal_probs"] - p_probs) * 100.0
                    did_pct = shift_v2_pct - shift_v1_pct

                    p_col1, p_col2, p_col3 = st.columns([0.95, 0.95, 1.55], gap="medium")
                    with p_col1:
                        with st.container(border=True):
                            st.markdown(
                                f'<div class="panel-title"><span>View 1 ({primary_view_tag.split()[0]})</span>'
                                f'<span style="font-size:0.76rem; color:{SILVER};">PRIMARY</span></div>',
                                unsafe_allow_html=True,
                            )
                            st.image(img_pil, caption=uploaded_file.name, use_container_width=True)

                    with p_col2:
                        with st.container(border=True):
                            st.markdown(
                                f'<div class="panel-title"><span>View 2 ({paired_view_tag.split()[0]})</span>'
                                f'<span style="font-size:0.76rem; color:{PERIWINKLE};">OPPOSITE</span></div>',
                                unsafe_allow_html=True,
                            )
                            st.image(paired_pil, caption=paired_file.name, use_container_width=True)

                    with p_col3:
                        with st.container(border=True):
                            pm1, pm2, pm3 = st.columns(3)
                            pm1.metric("Temp. Scaling", f"{p_ts:.1f}%", f"{p_ts - ts_pct:+.1f}% vs View 1", delta_color="normal")
                            pm2.metric("MC Dropout", f"{p_mc:.1f}%", f"{p_mc - mc_pct:+.1f}% vs View 1", delta_color="normal")
                            pm3.metric("Ensemble", f"{p_ens:.1f}%", f"{p_ens - ens_pct:+.1f}% vs View 1", delta_color="normal")

                            paired_df = pd.DataFrame({
                                "Pathology": DISEASES,
                                f"{primary_view_tag.split()[0]} (%)": np.round(probs * 100.0, 2),
                                f"{paired_view_tag.split()[0]} (%)": np.round(p_probs * 100.0, 2),
                                "View Diff Δ (%)": np.round(diff_probs_pct, 2),
                                "Mirror DiD ΔΔ (%)": np.round(did_pct, 2),
                            }).sort_values(f"{primary_view_tag.split()[0]} (%)", ascending=False)
                            st.dataframe(paired_df, hide_index=True, use_container_width=True)

                            st.caption(
                                "**View Diff Δ (%):** Probability change between opposite projections of the same person. "
                                "**Mirror DiD ΔΔ (%):** Difference-in-Difference comparing lateralization sensitivity across both views."
                            )

                    paired_export_block = {
                        "primary_projection": primary_view_tag,
                        "paired_projection": paired_view_tag,
                        "paired_file": paired_file.name,
                        "uncertainty_shift_pct": {
                            "temp_scaling_delta": round(p_ts - ts_pct, 2),
                            "mc_dropout_delta": round(p_mc - mc_pct, 2),
                            "deep_ensemble_delta": round(p_ens - ens_pct, 2),
                        },
                        "per_pathology_comparison_pct": {
                            DISEASES[i]: {
                                "view_1": round(float(probs[i]) * 100.0, 3),
                                "view_2": round(float(p_probs[i]) * 100.0, 3),
                                "view_diff_delta": round(float(diff_probs_pct[i]), 3),
                                "mirror_did_delta_delta": round(float(did_pct[i]), 3),
                            }
                            for i in range(len(DISEASES))
                        },
                    }

    # ==========================================
    # TAB 5: STUDY BENCHMARKS (DISTINCT VISIBLE CHART COLORS)
    # ==========================================
    with tab_bench:
        st.markdown("#### Calibration & Selective Localization Validation Benchmarks")
        st.caption("Evaluated on NIH ChestX-ray14 (25,596 test scans; n = 697 bounding-box scans) and CheXpert OOD.")
        b1, b2, b3 = st.columns(3, gap="medium")
        with b1:
            with st.container(border=True):
                st.metric("Mean Grad-CAM IoU (100% Coverage)", "0.2404", "Baseline n = 697 boxed scans", delta_color="off")
        with b2:
            with st.container(border=True):
                st.metric("Mean Grad-CAM IoU (80% Coverage)", "0.2629", "+0.0225 gain via Temp. Scaling", delta_color="normal")
        with b3:
            with st.container(border=True):
                st.metric("Platt Calibration ECE Reduction", "~97%", "+96.95% ECE drop (0.3770 → 0.0115)", delta_color="normal")

        c_rel, c_cov = st.columns(2, gap="medium")
        with c_rel:
            with st.container(border=True):
                st.markdown('<div class="panel-title"><span>Platt Reliability Curve (ECE 0.3770 → 0.0115)</span></div>', unsafe_allow_html=True)
                rel_wide = pd.DataFrame({
                    "Confidence": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
                    "Ideal Calibration": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
                    "Uncalibrated Raw": [0.01, 0.03, 0.06, 0.10, 0.14, 0.19, 0.25, 0.32, 0.41, 0.52],
                    "Platt Calibrated": [0.048, 0.146, 0.244, 0.349, 0.443, 0.556, 0.648, 0.754, 0.842, 0.938],
                })
                rel_long = rel_wide.melt("Confidence", var_name="Series", value_name="Empirical Rate")
                rel_chart = (
                    alt.Chart(rel_long)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("Confidence:Q", title="Mean Predicted Confidence"),
                        y=alt.Y("Empirical Rate:Q", title="Observed Positive Rate"),
                        color=alt.Color(
                            "Series:N",
                            scale=alt.Scale(
                                domain=["Platt Calibrated", "Ideal Calibration", "Uncalibrated Raw"],
                                range=[CHART_BLUE, CHART_GOLD, CHART_VIOLET],
                            ),
                        ),
                        strokeDash=alt.StrokeDash(
                            "Series:N",
                            scale=alt.Scale(
                                domain=["Platt Calibrated", "Ideal Calibration", "Uncalibrated Raw"],
                                range=[[1, 0], [5, 4], [2, 2]],
                            ),
                        ),
                        tooltip=["Confidence:Q", "Series:N", "Empirical Rate:Q"],
                    )
                    .configure_axis(labelFont="Times New Roman", titleFont="Times New Roman")
                    .configure_legend(labelFont="Times New Roman", titleFont="Times New Roman")
                    .properties(height=235)
                )
                st.altair_chart(rel_chart, use_container_width=True)

        with c_cov:
            with st.container(border=True):
                st.markdown('<div class="panel-title"><span>Selective Localization Projection (Coverage vs. IoU)</span></div>', unsafe_allow_html=True)
                cov_df = pd.DataFrame({
                    "Coverage": ["100%", "90%", "85%", "80%", "70%", "60%"],
                    "Mean IoU": [0.2404, 0.2512, 0.2578, 0.2629, 0.2695, 0.2748],
                    "Status": [
                        "Unfiltered Baseline (100%)",
                        "Selective Gain Projection",
                        "Selective Gain Projection",
                        "Selected Operating Point (80%)",
                        "Selective Gain Projection",
                        "Selective Gain Projection",
                    ],
                })
                cov_line = (
                    alt.Chart(cov_df)
                    .mark_line(strokeWidth=2.5, color=CHART_BLUE)
                    .encode(
                        x=alt.X("Coverage:N", sort=None, title="Retained Coverage"),
                        y=alt.Y("Mean IoU:Q", scale=alt.Scale(domain=[0.22, 0.29]), title="Grad-CAM Mean IoU"),
                        tooltip=["Coverage:N", "Mean IoU:Q", "Status:N"],
                    )
                )
                cov_pts = (
                    alt.Chart(cov_df)
                    .mark_circle(size=95)
                    .encode(
                        x=alt.X("Coverage:N", sort=None),
                        y=alt.Y("Mean IoU:Q"),
                        color=alt.Color(
                            "Status:N",
                            scale=alt.Scale(
                                domain=[
                                    "Unfiltered Baseline (100%)",
                                    "Selected Operating Point (80%)",
                                    "Selective Gain Projection",
                                ],
                                range=[CHART_SLATE, CHART_GOLD, CHART_VIOLET],
                            ),
                        ),
                        tooltip=["Coverage:N", "Mean IoU:Q", "Status:N"],
                    )
                )
                cov_chart = (
                    (cov_line + cov_pts)
                    .configure_axis(labelFont="Times New Roman", titleFont="Times New Roman")
                    .configure_legend(labelFont="Times New Roman", titleFont="Times New Roman")
                    .properties(height=235)
                )
                st.altair_chart(cov_chart, use_container_width=True)

    # ==========================================
    # 5. CLINICAL TRIAGE REPORT EXPORT
    # ==========================================
    st.divider()
    report_payload = {
        "system": "UnCXR Clinical Radiology AI Workstation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": uploaded_file.name,
        "projection_scope": "Frontal (PA / AP)",
        "stage_1_screening": {
            "verdict": "Normal" if is_normal else DISEASES[top_idx],
            "detection_threshold_pct": round(disease_thresh_pct, 2),
            "calibrated_probabilities_pct": {
                DISEASES[i]: round(float(probs[i]) * 100.0, 3) for i in range(len(DISEASES))
            },
        },
        "stage_2_uncertainty_triage": {
            "triage_tier": badge,
            "abstention_gate_pct": round(high_gate_pct, 2),
            "temperature_scaling_entropy_pct": round(ts_pct, 2),
            "mc_dropout_20pass_pct": round(mc_pct, 2),
            "deep_ensemble_3model_pct": round(ens_pct, 2),
            "ood_shift_flag": bool(ood_shift),
            "decomposition_summary": uq_explanation,
        },
    }
    if paired_export_block is not None:
        report_payload["paired_opposite_projection_audit"] = paired_export_block

    st.download_button(
        label="📥 Export Clinical Triage Report (.JSON)",
        data=json.dumps(report_payload, indent=2),
        file_name=f"uncxr_triage_{Path(uploaded_file.name).stem}.json",
        mime="application/json",
    )
