from pathlib import Path
import sys
import urllib.request

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import streamlit as st
import torch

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

    /* High-Contrast Hero Header */
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        border-radius: 14px;
        padding: 1.4rem 1.7rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px -6px rgba(15, 23, 42, 0.25);
    }
    .hero-box h2 {
        color: #ffffff !important;
        margin: 8px 0 4px 0 !important;
        font-size: 1.6rem !important;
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

    /* Theme-Adaptive Glass Cards */
    .glass-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        color: var(--text-color);
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
    }
    .glass-card:hover {
        transform: translateY(-3px);
        border-color: #0284c7;
        box-shadow: 0 10px 22px -8px rgba(0, 0, 0, 0.15);
    }

    /* High-Contrast Triage Banners */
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
def load_platt_params():
    """Load per-class Platt scaling parameters (a, b) saved in preds/."""
    params = {}
    for seed in (10, 20, 30):
        a_path = PREDS_DIR / f"platt_seed{seed}_a.npy"
        b_path = PREDS_DIR / f"platt_seed{seed}_b.npy"
        if a_path.exists() and b_path.exists():
            params[seed] = (np.load(a_path), np.load(b_path))
    return params


def calibrate_logits(logits_np: np.ndarray, seed: int, platt_params: dict) -> np.ndarray:
    """Apply Per-Class Platt Scaling if available (Seed 10/20), else Temperature Scaling (Seed 30)."""
    if seed in platt_params:
        a, b = platt_params[seed]
        scaled = a * logits_np + b
    else:
        scaled = logits_np / 1.1358
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0)))


def run_ensemble_prediction(tensor_img: torch.Tensor, models_by_seed: dict, platt_params: dict):
    seed_probs = []
    with torch.no_grad():
        for seed in (10, 30):
            logits_np = models_by_seed[seed](tensor_img).squeeze(0).cpu().numpy()
            seed_probs.append(calibrate_logits(logits_np, seed, platt_params))

    probs_2x7 = np.stack(seed_probs, axis=0)
    probs = np.mean(probs_2x7, axis=0)
    conf_unc = float(1.0 - np.max(probs))             # #1 ranked error/IoU detector in slides
    ens_unc = float(np.mean(np.std(probs_2x7, axis=0)))  # Cross-seed epistemic disagreement
    return probs, conf_unc, ens_unc


def generate_clean_cam(
    cam_model,
    tensor_img: torch.Tensor,
    img_np: np.ndarray,
    target_idx: int,
    method: str = "Grad-CAM++",
    mask_borders: bool = True,
) -> np.ndarray:
    """Compute Grad-CAM or Grad-CAM++ with optional peripheral arm/air suppression."""
    target_layers = [cam_model.features[-1]]
    cam_cls = GradCAMPlusPlus if method == "Grad-CAM++" else GradCAM

    with cam_cls(model=cam_model, target_layers=target_layers) as cam:
        grayscale_cam = cam(
            input_tensor=tensor_img,
            targets=[ClassifierOutputTarget(target_idx)],
        )[0, :]

    if mask_borders:
        h, w = grayscale_cam.shape
        spatial_mask = np.zeros((h, w), dtype=np.float32)
        spatial_mask[int(0.05 * h) : int(0.95 * h), int(0.12 * w) : int(0.88 * w)] = 1.0
        spatial_mask = cv2.GaussianBlur(spatial_mask, (31, 31), 0)

        gray_img = np.mean(img_np, axis=2)
        body_mask = (gray_img > 0.08).astype(np.float32)
        body_mask = cv2.GaussianBlur(body_mask, (15, 15), 0)

        grayscale_cam = grayscale_cam * spatial_mask * body_mask
        if grayscale_cam.max() > 0:
            grayscale_cam = grayscale_cam / grayscale_cam.max()

    heatmap_color = cv2.applyColorMap(np.uint8(255 * grayscale_cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.clip(0.62 * img_np + 0.38 * heatmap_rgb, 0.0, 1.0)
    return (overlay * 255).astype(np.uint8)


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
        bar_color = "#0284c7" if idx == 0 else ("#6366f1" if p >= 0.25 else "#64748b")
        weight = "700" if idx == 0 else "500"
        bars_html += f"""
        <div class="prob-row">
            <div class="prob-header">
                <span style="font-weight:{weight}; color:var(--text-color);">{disease}</span>
                <span style="font-family:monospace; color:var(--text-color);">{float(p):.4f}</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill" style="width:{pct:.1f}%; background:{bar_color};"></div>
            </div>
        </div>
        """
    st.markdown(bars_html, unsafe_allow_html=True)


low_cut, high_cut = get_uncertainty_cutoffs()
models_by_seed, ckpt_status = load_ensemble_models()
platt_params = load_platt_params()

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
        <p>Per-Class Platt Calibration • Epistemic Uncertainty Gating • Grad-CAM++ Explainability</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🫁 UnCXR Workbench")
    st.caption("DenseNet-121 Ensemble (Seeds 10 & 30)")
    st.divider()

    cam_seed = st.selectbox("Checkpoint Seed", [10, 30], index=0)
    cam_method = st.radio("Saliency Method", ["Grad-CAM++", "Grad-CAM"], horizontal=True)
    target_choice = st.selectbox(
        "Target Pathology",
        ["Auto (Top Prediction)"] + DISEASES,
        index=0,
    )
    mask_borders = st.checkbox(
        "Suppress Peripheral Arm / Air Artifacts",
        value=True,
        help="Applies thoracic spatial prior to prevent Grad-CAM bleed onto soft tissue outside the ribcage.",
    )
    compare_reversed = st.checkbox(
        "Compare with Horizontally Reversed X-Ray (Flip Audit)",
        value=False,
        help="Mirrors the radiograph left-to-right to evaluate anatomical lateralization & prediction shift.",
    )
    force_cam = st.checkbox(
        "Override High-Uncertainty Heatmap Gate",
        value=False,
        help="By default, heatmaps are gated when uncertainty reaches the High tercile.",
    )
    st.divider()
    with st.expander("Model & Calibration Status", expanded=False):
        st.write(f"**Seed 10:** `{ckpt_status.get(10, 'unknown')}` (Platt: `{10 in platt_params}`)")
        st.write(f"**Seed 30:** `{ckpt_status.get(30, 'unknown')}` (Temp T=1.1358)")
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
            <div class="glass-card reveal-2" style="text-align:center; padding:2.2rem 1.5rem; margin-top:0.6rem;">
                <div style="font-size:2rem; margin-bottom:0.4rem;">🩻</div>
                <div style="font-size:1.1rem; font-weight:700; margin-bottom:0.35rem;">Ready for Chest X-Ray Inference</div>
                <div style="opacity:0.8; max-width:540px; margin:0 auto; font-size:0.9rem;">
                    Upload a PNG or JPG chest radiograph above to run Per-Class Platt calibrated inference,
                    epistemic uncertainty triage, and Grad-CAM++ spatial localization.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        with st.status("Running calibrated ensemble & saliency hooks...", expanded=False) as status:
            img_pil = Image.open(uploaded_file).convert("RGB")
            img_np, tensor_img = preprocess_xray(img_pil)
            probs, conf_unc, ens_unc = run_ensemble_prediction(
                tensor_img, models_by_seed, platt_params
            )
            unc_score = ens_unc
            status.update(label="Analysis complete", state="complete")

        # Smooth-scroll anchor navigation pills
        st.markdown(
            """
            <div class="nav-pills reveal-1">
                <a class="nav-pill" href="#triage-section">1. Uncertainty Triage</a>
                <a class="nav-pill" href="#imaging-section">2. Radiograph & Saliency</a>
                <a class="nav-pill" href="#probabilities-section">3. Calibrated Probabilities</a>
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
                    <div style="font-size:0.86rem; opacity:0.92;">
                        Ensemble Disagreement: <b>{ens_unc:.4f}</b> &nbsp;•&nbsp;
                        Calibrated Confidence Unc.: <b>{conf_unc:.4f}</b> &nbsp;•&nbsp;
                        Tercile Cut-offs: <b>{low_cut:.4f}</b> / <b>{high_cut:.4f}</b>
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
                    <div style="opacity:0.72; font-size:0.76rem; font-weight:600; text-transform:uppercase;">Top Calibrated Finding</div>
                    <div style="font-size:1.5rem; font-weight:700; color:#0284c7; margin:4px 0;">{DISEASES[top_idx]}</div>
                    <div style="font-size:0.85rem; opacity:0.88;">Platt-Calibrated Prob: <b>{probs[top_idx]*100:.2f}%</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="glass-card reveal-2">
                    <div style="opacity:0.72; font-size:0.76rem; font-weight:600; text-transform:uppercase;">Uncertainty Metrics</div>
                    <div style="font-size:1.5rem; font-weight:700; margin:4px 0;">{ens_unc:.4f} <span style="font-size:0.9rem; font-weight:500; opacity:0.75;">(Ens)</span></div>
                    <div style="font-size:0.85rem; opacity:0.88;">Confidence Unc (1 - p_max): <b>{conf_unc:.4f}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="glass-card reveal-3">
                    <div style="opacity:0.72; font-size:0.76rem; font-weight:600; text-transform:uppercase;">Active Saliency Target</div>
                    <div style="font-size:1.5rem; font-weight:700; color:#7c3aed; margin:4px 0;">{DISEASES[active_idx]}</div>
                    <div style="font-size:0.85rem; opacity:0.88;">Method: <b>{cam_method}</b> • Seed {cam_seed}</div>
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
            st.markdown(f"#### {cam_method} Explainability")
            if badge == "High Uncertainty" and not force_cam:
                st.warning("Heatmap hidden due to High Uncertainty.")
            else:
                try:
                    overlay_uint8 = generate_clean_cam(
                        cam_model=models_by_seed[cam_seed],
                        tensor_img=tensor_img,
                        img_np=img_np,
                        target_idx=active_idx,
                        method=cam_method,
                        mask_borders=mask_borders,
                    )
                    st.image(
                        overlay_uint8,
                        caption=f"{cam_method} Overlay ({DISEASES[active_idx]} | Seed {cam_seed})",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.info(f"Grad-CAM overlay unavailable in this environment: {exc}")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_probs:
            st.markdown('<div id="probabilities-section"></div>', unsafe_allow_html=True)
            st.markdown('<div class="glass-card reveal-3">', unsafe_allow_html=True)
            st.markdown("#### Calibrated Probabilities")
            render_probability_bars(probs)
            st.markdown("</div>", unsafe_allow_html=True)

        # --- OPTIONAL LEFT-RIGHT REVERSAL AUDIT ---
        if compare_reversed:
            st.divider()
            st.subheader("🔄 Anatomical Orientation & Left-Right Reversal Audit")
            st.caption(
                "Comparing canonical orientation vs. horizontally mirrored radiograph (simulating reversed L/R placement or situs inversus)."
            )

            rev_pil = ImageOps.mirror(img_pil)
            rev_np, rev_tensor = preprocess_xray(rev_pil)
            rev_probs, rev_conf_unc, rev_ens_unc = run_ensemble_prediction(
                rev_tensor, models_by_seed, platt_params
            )
            rev_badge, _, _, _ = get_badge_style(rev_ens_unc, low_cut, high_cut)

            r1, r2, r3 = st.columns([1.05, 1.05, 1.15], gap="medium")
            with r1:
                st.image(rev_pil, caption="Horizontally Reversed X-Ray (Mirrored L/R)", use_container_width=True)
            with r2:
                try:
                    rev_overlay = generate_clean_cam(
                        cam_model=models_by_seed[cam_seed],
                        tensor_img=rev_tensor,
                        img_np=rev_np,
                        target_idx=active_idx,
                        method=cam_method,
                        mask_borders=mask_borders,
                    )
                    st.image(
                        rev_overlay,
                        caption=f"Reversed {cam_method} ({DISEASES[active_idx]} | Seed {cam_seed})",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.info(f"Reversed saliency unavailable: {exc}")
            with r3:
                st.metric(
                    "Reversed Ensemble Uncertainty",
                    f"{rev_ens_unc:.4f}",
                    f"{rev_ens_unc - ens_unc:+.4f} vs original ({rev_badge})",
                )
                delta_df = pd.DataFrame({
                    "Pathology": DISEASES,
                    "Original": np.round(probs, 4),
                    "Reversed": np.round(rev_probs, 4),
                    "Shift (Δ)": np.round(rev_probs - probs, 4),
                }).sort_values("Original", ascending=False)
                st.dataframe(delta_df, hide_index=True, use_container_width=True)

else:
    # --- EXPLICIT PRE-COMPUTED TEST SET BROWSER ---
    test_mc = load_test_mc()
    if test_mc is None:
        st.info("No test MC array found at preds/mc_seed10_test.npy yet.")
    else:
        sample_idx = st.slider("Select Test Sample Index", 0, test_mc.shape[1] - 1, 0)
        probs = np.mean(test_mc[:, sample_idx, :], axis=0)
        unc_score = float(np.mean(np.std(test_mc[:, sample_idx, :], axis=0)))
        conf_unc = float(1.0 - np.max(probs))
        badge, banner_cls, dot_cls, title_msg = get_badge_style(unc_score, low_cut, high_cut)

        st.markdown(
            f"""
            <div class="triage-banner {banner_cls} reveal-1">
                <div class="pulse-dot {dot_cls}"></div>
                <div>
                    <div style="font-weight:700; font-size:1.02rem;">{title_msg} (Test Index #{sample_idx})</div>
                    <div style="font-size:0.86rem; opacity:0.92;">
                        MC Dropout Uncertainty: <b>{unc_score:.4f}</b> &nbsp;•&nbsp;
                        Confidence Unc.: <b>{conf_unc:.4f}</b> &nbsp;•&nbsp;
                        Cut-offs: <b>{low_cut:.4f}</b> / <b>{high_cut:.4f}</b>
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
            "Switch to 'Upload Chest X-Ray (Live Inference)' above to run live Grad-CAM++ overlays."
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
