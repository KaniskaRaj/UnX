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

from packaging.version import Version

# Newer Streamlit uses width="stretch"; older versions use use_container_width
FIT = {"width": "stretch"} if Version(st.__version__.split("+")[0]) >= Version("1.50.0") else {"use_container_width": True}

st.set_page_config(page_title="UnCXR", page_icon="🫁", layout="wide", initial_sidebar_state="expanded")

# ---------- design: one calm reading-room palette, one accent ----------
OK, WARN, BAD, ACCENT = "#4ade80", "#fbbf24", "#f87171", "#5eead4"
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');
html, body, [class*="css"] { font-family:'IBM Plex Sans',sans-serif !important; }
.block-container { padding-top:1.2rem; max-width:1400px; }
header[data-testid="stHeader"] { background:transparent; }
.mono { font-family:'IBM Plex Mono',monospace !important; }
.topbar { display:flex; justify-content:space-between; align-items:baseline; padding-bottom:.6rem;
          border-bottom:1px solid #2a303a; margin-bottom:1rem; }
.topbar h1 { font-size:1.25rem; font-weight:600; margin:0; padding:0; }
.topbar span { color:#8b95a5; font-size:.85rem; }
.verdict { border-left:4px solid var(--c); background:#1a1e25; border-radius:6px; padding:.9rem 1.1rem; margin-bottom:.8rem; }
.verdict .t { font-size:1.55rem; font-weight:600; line-height:1.2; }
.verdict .s { color:#9aa4b2; font-size:.88rem; margin-top:.25rem; }
.tier { display:flex; gap:.7rem; align-items:flex-start; padding:.75rem 1rem; border-radius:6px;
        background:#1a1e25; border:1px solid var(--c); margin-bottom:1rem; }
.dot { width:10px; height:10px; border-radius:50%; background:var(--c); margin-top:.4rem; flex-shrink:0; }
.tier b { font-size:.95rem; } .tier div div { color:#9aa4b2; font-size:.82rem; margin-top:.15rem; }
.row { display:grid; grid-template-columns:110px 1fr 62px; align-items:center; gap:.6rem; margin:.5rem 0; font-size:.88rem; }
.track { position:relative; height:8px; background:#262c36; border-radius:4px; }
.fill { height:100%; border-radius:4px; }
.cut { position:absolute; top:-4px; bottom:-4px; width:2px; background:#f87171; }
.val { text-align:right; }
.cap { color:#8b95a5; font-size:.78rem; margin-top:.4rem; }
.stTabs [data-baseweb="tab-list"] { gap:1.2rem; border-bottom:1px solid #2a303a; }
@media (prefers-reduced-motion: no-preference) { .fill { transition:width .5s ease; } }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- constants ----------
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
MC_STD_SCALE, ENS_STD_SCALE, OOD_ENS_PCT_THRESHOLD = 0.030, 0.150, 55.0
DISEASES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Pneumonia", "Pneumothorax"]


# ---------- model + inference (unchanged logic) ----------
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
    models, status = {}, {}
    for seed in seeds:
        ckpt_path = CKPT_DIR / f"seed{seed}.pt"
        present = ckpt_path.exists()
        if not present:
            try:
                urllib.request.urlretrieve(RELEASE_URLS[seed], ckpt_path)
                present = ckpt_path.exists()
            except Exception as exc:
                status[seed] = f"download failed: {exc}"
        model = build_model(num_classes=len(DISEASES), dropout_rate=0.2)
        if present:
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                raw = _extract_state_dict(ckpt)
                model.load_state_dict({k.replace("module.", ""): v for k, v in raw.items()}, strict=False)
                status[seed] = "loaded"
            except Exception as exc:
                status[seed] = f"load failed: {exc}"
        else:
            status.setdefault(seed, "missing checkpoint")
        model.eval()
        models[seed] = model
    return models, status


def preprocess_xray(pil_img):
    img_np = np.array(pil_img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    t = torch.from_numpy(((img_np - mean) / std).transpose(2, 0, 1)).unsqueeze(0).float()
    return img_np, t


@st.cache_data
def load_primary_platt_params():
    a, b = PREDS_DIR / f"platt_seed{PRIMARY_SEED}_a.npy", PREDS_DIR / f"platt_seed{PRIMARY_SEED}_b.npy"
    return (np.load(a), np.load(b)) if a.exists() and b.exists() else None


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _entropy_pct(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(np.mean(-(p * np.log2(p) + (1 - p) * np.log2(1 - p))) * 100.0)


def _enable_dropout(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def run_uncertainty(tensor_img, models, platt_ab, mc_passes=20):
    seeds = [s for s in ENSEMBLE_SEEDS if s in models]
    primary = PRIMARY_SEED if PRIMARY_SEED in models else seeds[0]
    pm = models[primary]
    logits = {}
    with torch.no_grad():
        for s in seeds:
            models[s].eval()
            logits[s] = models[s](tensor_img).squeeze(0).cpu().numpy()
    lp = logits[primary]
    cal = lambda z: _sig(platt_ab[0] * z + platt_ab[1]) if platt_ab is not None else _sig(z / TEMP_SCALAR)
    ts_pct = _entropy_pct(_sig(lp / TEMP_SCALAR))
    _enable_dropout(pm)
    with torch.no_grad():
        mc = np.stack([cal(pm(tensor_img).squeeze(0).cpu().numpy()) for _ in range(mc_passes)])
    pm.eval()
    mc_std = float(np.mean(np.std(mc, axis=0)))
    ens_std = float(np.mean(np.std(np.stack([_sig(logits[s] / TEMP_SCALAR) for s in seeds]), axis=0)))
    return {
        "cal_probs": cal(lp), "ts": ts_pct,
        "mc": min(mc_std / MC_STD_SCALE * 100, 100.0), "mc_std": mc_std,
        "ens": min(ens_std / ENS_STD_SCALE * 100, 100.0), "ens_std": ens_std, "n_ens": len(seeds),
    }


# cached on file bytes: slider moves no longer re-run the models
@st.cache_data(show_spinner=False)
def cached_analysis(file_bytes: bytes, mirrored: bool, _models, _platt):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    if mirrored:
        img = ImageOps.mirror(img)
    img_np, t = preprocess_xray(img)
    return run_uncertainty(t, _models, _platt)


@st.cache_data(show_spinner=False)
def cached_cam(file_bytes: bytes, mirrored: bool, target_idx: int, mask: bool, alpha: float, _model):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    if mirrored:
        img = ImageOps.mirror(img)
    img_np, t = preprocess_xray(img)
    _model.eval()
    with GradCAM(model=_model, target_layers=[_model.features[-1]]) as cam:
        g = cam(input_tensor=t, targets=[ClassifierOutputTarget(target_idx)])[0, :]
    if mask:
        h, w = g.shape
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        box = ((yy / h >= 0.14) & (yy / h <= 0.66) & (xx / w >= 0.16) & (xx / w <= 0.84)).astype(np.float32)
        body = cv2.GaussianBlur((np.mean(img_np, axis=2) > 0.05).astype(np.float32), (15, 15), 0)
        g = g * cv2.GaussianBlur(box, (31, 31), 0) * body
        peak = float(g.max())
        if peak > 0:
            g = np.clip(g / max(peak, 0.25), 0.0, 1.0)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * g), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB) / 255.0
    out = np.clip((1 - alpha) * img_np + alpha * heat, 0, 1)
    return (out * 255).astype(np.uint8)


def triage(ts_pct, gate):
    if ts_pct < 55.0:
        return "Low uncertainty", OK, "Localization is reliable enough to review."
    if ts_pct < gate:
        return "Medium uncertainty", WARN, "Read the heatmap with caution."
    return "High uncertainty", BAD, "Defer to a radiologist. Heatmap is hidden by default."


def uncertainty_source(ts, ens):
    if ens >= OOD_ENS_PCT_THRESHOLD and ts >= 70:
        return "Overlapping findings and model disagreement. Possibly an atypical or out-of-distribution scan."
    if ens >= OOD_ENS_PCT_THRESHOLD:
        return "The three models disagree. The scan may differ from the training data."
    if ts >= 70:
        return "The models agree but the findings overlap (e.g. effusion, consolidation, atelectasis)."
    return "Models agree and the prediction is sharp."


def prob_bars(probs, thresh):
    rows = ""
    for name, p in sorted(zip(DISEASES, probs), key=lambda x: -x[1]):
        pct = float(p) * 100
        pos = pct >= thresh
        color = ACCENT if pos else "#475569"
        rows += (
            f'<div class="row"><span style="font-weight:{600 if pos else 400}">{name}</span>'
            f'<div class="track"><div class="fill" style="width:{min(max(pct,1.5),100):.1f}%;background:{color}"></div>'
            f'<div class="cut" style="left:{min(thresh,99):.1f}%"></div></div>'
            f'<span class="val mono">{pct:.1f}%</span></div>'
        )
    st.markdown(rows + f'<div class="cap">Red line marks the {thresh:.1f}% detection threshold.</div>', unsafe_allow_html=True)


def meter(label, pct, note):
    c = OK if pct < 55 else WARN if pct < 75 else BAD
    st.markdown(
        f'<div class="row" style="grid-template-columns:150px 1fr 62px"><span>{label}</span>'
        f'<div class="track"><div class="fill" style="width:{max(pct,1.5):.1f}%;background:{c}"></div></div>'
        f'<span class="val mono">{pct:.0f}%</span></div><div class="cap" style="margin:-.3rem 0 .6rem">{note}</div>',
        unsafe_allow_html=True,
    )


models, ckpt_status = load_ensemble_models(ENSEMBLE_SEEDS)
platt_ab = load_primary_platt_params()
loaded = sum(1 for s in ENSEMBLE_SEEDS if ckpt_status.get(s) == "loaded")

st.markdown(
    f'<div class="topbar"><h1>UnCXR</h1><span>Chest X-ray screening with uncertainty triage · '
    f'{loaded}/{len(ENSEMBLE_SEEDS)} models · {"Platt" if platt_ab is not None else "Temperature"} calibration</span></div>',
    unsafe_allow_html=True,
)

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### Controls")
    thresh = st.slider("Detection threshold (%)", 0.5, 30.0, 3.0, 0.5,
                       help="Findings at or above this calibrated probability count as detected.")
    with st.expander("Advanced"):
        gate = st.slider("Hide heatmap when uncertainty is above (%)", 40.0, 95.0, 75.0, 2.5)
        force_cam = st.checkbox("Show heatmap anyway", False)
        mask = st.checkbox("Limit heatmap to lung fields", True)
    st.divider()
    st.caption("Research prototype. Not cleared for clinical diagnosis.")

up = st.file_uploader("Upload a frontal chest X-ray", type=["png", "jpg", "jpeg"])
if up is None:
    st.info("Upload a PNG or JPG chest X-ray to see findings, uncertainty and a heatmap.")
    st.stop()

fb = up.getvalue()
img_pil = Image.open(io.BytesIO(fb)).convert("RGB")
with st.spinner("Analyzing: 3 models and 20 dropout passes"):
    res = cached_analysis(fb, False, models, platt_ab)

probs, ts, mc, ens = res["cal_probs"], res["ts"], res["mc"], res["ens"]
top = int(np.argmax(probs))
top_pct = float(probs[top]) * 100
normal = top_pct < thresh
found = [(DISEASES[i], float(probs[i]) * 100) for i in np.argsort(probs)[::-1] if probs[i] * 100 >= thresh]
tier, tier_c, tier_msg = triage(ts, gate)
ood = ens >= OOD_ENS_PCT_THRESHOLD
cam_model = models.get(PRIMARY_SEED, next(iter(models.values())))
hidden = (not normal) and tier == "High uncertainty" and not force_cam

left, right = st.columns([3, 2], gap="large")

# ---------- left: the image is the hero ----------
with left:
    c1, c2 = st.columns([3, 2])
    view = c1.segmented_control("View", ["Original", "Heatmap", "Side by side"], default="Original",
                                label_visibility="collapsed") or "Original"
    opacity = c2.slider("Heatmap opacity", 15, 75, 38, 5, disabled=normal or hidden, label_visibility="collapsed",
                        help="Heatmap opacity") / 100

    cam_img = None
    if view != "Original":
        if normal:
            st.info(f"No heatmap: every probability is below {thresh:.1f}%.")
        elif hidden:
            st.warning(f"Heatmap hidden: uncertainty {ts:.0f}% is above the {gate:.0f}% limit. "
                       "Turn on 'Show heatmap anyway' under Advanced to view it.")
        else:
            cam_img = cached_cam(fb, False, top, mask, opacity, cam_model)

    if view == "Side by side" and cam_img is not None:
        a, b = st.columns(2)
        a.image(img_pil, caption="Original", **FIT)
        b.image(cam_img, caption=f"Heatmap: {DISEASES[top]}", **FIT)
    elif view == "Heatmap" and cam_img is not None:
        st.image(cam_img, caption=f"Heatmap: {DISEASES[top]}", **FIT)
    else:
        # Original view, or any heatmap view with nothing to show (normal scan / gated):
        # the notice above explains why, and the plain radiograph is displayed once.
        st.image(img_pil, caption=up.name, **FIT)

# ---------- right: verdict, triage, probabilities ----------
with right:
    if normal:
        st.markdown(
            f'<div class="verdict" style="--c:{OK}"><div class="t">Normal</div><div class="s">All 7 findings are below '
            f'{thresh:.1f}%. Highest: {DISEASES[top]} at {top_pct:.1f}%.</div></div>', unsafe_allow_html=True)
    else:
        extra = ""
        if len(found) > 1:
            extra = " Also above threshold: " + ", ".join(f"{n} ({s:.1f}%)" for n, s in found[1:]) + "."
        st.markdown(
            f'<div class="verdict" style="--c:{ACCENT}"><div class="t">{DISEASES[top]} · {top_pct:.1f}%</div>'
            f'<div class="s">Main finding.{extra}</div></div>', unsafe_allow_html=True)

    flag = "Models disagree: possible out-of-distribution scan." if ood else "Models agree."
    st.markdown(
        f'<div class="tier" style="--c:{tier_c}"><span class="dot"></span><div><b>{tier}</b>'
        f'<div>{tier_msg} {flag}</div></div></div>', unsafe_allow_html=True)

    st.markdown("**Findings**")
    prob_bars(probs, thresh)

# ---------- details ----------
t_unc, t_flip, t_bench, t_export = st.tabs(["Uncertainty", "Left-right check", "Benchmarks", "Report"])

with t_unc:
    st.caption(uncertainty_source(ts, ens))
    meter("Temperature scaling", ts, f"Decides the triage tier. Entropy at T = {TEMP_SCALAR}.")
    meter("MC dropout", mc, f"20 passes. Std {res['mc_std']:.4f}.")
    meter(f"Deep ensemble ({res['n_ens']})", ens, f"Disagreement between seeds. Std {res['ens_std']:.4f}.")

with t_flip:
    st.caption("Mirrors the X-ray left to right and re-runs the models. Large shifts suggest the model relies on side-specific cues.")
    if st.toggle("Run left-right check", False):
        rev = cached_analysis(fb, True, models, platt_ab)
        m1, m2, m3 = st.columns(3)
        m1.metric("Temperature scaling", f"{rev['ts']:.1f}%", f"{rev['ts']-ts:+.1f}%")
        m2.metric("MC dropout", f"{rev['mc']:.1f}%", f"{rev['mc']-mc:+.1f}%")
        m3.metric("Ensemble", f"{rev['ens']:.1f}%", f"{rev['ens']-ens:+.1f}%")
        if not normal and not hidden:
            a, b = st.columns(2)
            a.image(cached_cam(fb, False, top, mask, opacity, cam_model), caption="Original", **FIT)
            b.image(cached_cam(fb, True, top, mask, opacity, cam_model), caption="Mirrored", **FIT)
        st.dataframe(pd.DataFrame({
            "Finding": DISEASES,
            "Original (%)": np.round(probs * 100, 2),
            "Mirrored (%)": np.round(rev["cal_probs"] * 100, 2),
            "Shift": np.round((rev["cal_probs"] - probs) * 100, 2),
        }).sort_values("Original (%)", ascending=False), hide_index=True, **FIT)

with t_bench:
    st.caption("NIH ChestX-ray14 test set (25,596 scans, 697 with bounding boxes) and CheXpert for out-of-distribution.")
    b1, b2, b3 = st.columns(3)
    b1.metric("Grad-CAM IoU, all scans", "0.2404")
    b2.metric("Grad-CAM IoU, top 80% confident", "0.2629", "+0.0225")
    b3.metric("Calibration error (ECE)", "0.0115", "from 0.3770", delta_color="off")
    cov_file = PREDS_DIR / "coverage_iou.csv"  # columns: coverage, mean_iou (optional, from your eval)
    if cov_file.exists():
        cov = pd.read_csv(cov_file).set_index("coverage")
        st.line_chart(cov, height=220)
        st.caption("Measured on the test set. Keeping only the most confident scans raises localization quality.")
    else:
        st.caption("Measured: 0.2404 at 100% coverage and 0.2629 at 80%. "
                   "Add preds/coverage_iou.csv (coverage, mean_iou) to plot the full curve.")

with t_export:
    report = {
        "system": "UnCXR",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": up.name,
        "screening": {
            "verdict": "Normal" if normal else DISEASES[top],
            "detection_threshold_pct": round(thresh, 2),
            "calibrated_probabilities_pct": {DISEASES[i]: round(float(probs[i]) * 100, 3) for i in range(len(DISEASES))},
        },
        "uncertainty": {
            "triage_tier": tier, "abstention_gate_pct": round(gate, 2),
            "temperature_scaling_pct": round(ts, 2), "mc_dropout_pct": round(mc, 2),
            "deep_ensemble_pct": round(ens, 2), "ood_flag": bool(ood), "summary": uncertainty_source(ts, ens),
        },
    }
    st.download_button("Download report (JSON)", json.dumps(report, indent=2),
                       file_name=f"uncxr_{Path(up.name).stem}.json", mime="application/json")
