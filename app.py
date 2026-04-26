# encoding: utf-8
"""
CheXNet Gradio Web Application — Full Feature Edition
------------------------------------------------------
Features:
  • Premium glassmorphism dark UI
  • Adjustable risk threshold (no re-inference)
  • Image enhancement (brightness / contrast)
  • CSV download of results
  • Example images quick-load
  • Overall risk gauge chart
  • Top-3 disease side-by-side heatmaps
  • gr.State for instant threshold updates

Run:
    python app.py
Then open: http://localhost:7860
"""

import os, re, io, csv, tempfile
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import gradio as gr
import warnings
warnings.filterwarnings('ignore')

# ── Constants ─────────────────────────────────────────────────────────────────
CKPT_PATH   = 'model.pth.tar'
N_CLASSES   = 14
CLASS_NAMES = [
    'Atelectasis',   'Cardiomegaly',  'Effusion',         'Infiltration',
    'Mass',          'Nodule',        'Pneumonia',        'Pneumothorax',
    'Consolidation', 'Edema',         'Emphysema',        'Fibrosis',
    'Pleural Thickening', 'Hernia',
]
DISEASE_INFO = {
    'Atelectasis':        'Partial or complete lung collapse',
    'Cardiomegaly':       'Enlarged heart shadow on imaging',
    'Effusion':           'Fluid accumulation around the lungs',
    'Infiltration':       'Hazy opacity in lung parenchyma',
    'Mass':               'Opacity > 3 cm (may indicate tumor)',
    'Nodule':             'Small focal opacity < 3 cm',
    'Pneumonia':          'Lung infection / consolidative inflammation',
    'Pneumothorax':       'Air in the pleural space (collapsed lung)',
    'Consolidation':      'Alveolar airspaces filled with fluid/cells',
    'Edema':              'Pulmonary fluid overload / heart failure pattern',
    'Emphysema':          'Air trapping & parenchymal destruction (COPD)',
    'Fibrosis':           'Interstitial lung scarring / ILD pattern',
    'Pleural Thickening': 'Thickening of the pleural lining',
    'Hernia':             'Herniated abdominal contents into chest',
}
# Approximate clinical severity weights (for overall risk score)
SEVERITY_W = np.array([
    0.70, 0.80, 0.75, 0.65, 0.90, 0.80, 0.85, 0.95,
    0.70, 0.85, 0.70, 0.75, 0.65, 0.60
])

# ── Globals ────────────────────────────────────────────────────────────────────
_model        = None
_device       = None
_feature_maps = []
_cam_weights  = None

# ── Color Palette ──────────────────────────────────────────────────────────────
BG      = '#080e1c'
CARD    = '#0f172a'
MID     = '#1a2540'
HIGH    = '#f43f5e'
MED     = '#f59e0b'
LOW     = '#22d3ee'
ACCENT  = '#818cf8'
TEXT    = '#e2e8f0'
MUTED   = '#64748b'


# ══════════════════════════════════════════════════════════════════════════════
#  Model
# ══════════════════════════════════════════════════════════════════════════════
class DenseNet121(nn.Module):
    def __init__(self, out_size):
        super().__init__()
        try:
            self.densenet121 = torchvision.models.densenet121(
                weights=torchvision.models.DenseNet121_Weights.DEFAULT)
        except AttributeError:
            self.densenet121 = torchvision.models.densenet121(pretrained=True)
        n = self.densenet121.classifier.in_features
        self.densenet121.classifier = nn.Sequential(nn.Linear(n, out_size), nn.Sigmoid())

    def forward(self, x):
        return self.densenet121(x)


def _hook_fn(module, input, output):
    _feature_maps.clear()
    _feature_maps.append(output.detach())


def load_model():
    global _model, _device, _cam_weights
    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[CheXNet] Device: {_device}")
    _model = DenseNet121(N_CLASSES).to(_device)
    if not os.path.isfile(CKPT_PATH):
        print("[ERROR] model.pth.tar not found!")
        return False
    ckpt = torch.load(CKPT_PATH, map_location=_device)
    new_sd = {}
    for k, v in ckpt['state_dict'].items():
        k = k.replace('module.', '')
        k = re.sub(r'(norm|conv)\.([12])', r'\1\2', k)
        new_sd[k] = v
    _model.load_state_dict(new_sd)
    _model.eval()
    _model.densenet121.features.register_forward_hook(_hook_fn)
    _cam_weights = _model.densenet121.classifier[0].weight.data
    print("[CheXNet] Model ready ✓")
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  Image Helpers
# ══════════════════════════════════════════════════════════════════════════════
def enhance_image(pil, brightness=1.0, contrast=1.0):
    """Apply brightness/contrast enhancement to PIL image."""
    if brightness != 1.0:
        pil = ImageEnhance.Brightness(pil).enhance(brightness)
    if contrast != 1.0:
        pil = ImageEnhance.Contrast(pil).enhance(contrast)
    return pil


def _tencrop_tf():
    norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    return transforms.Compose([
        transforms.Resize(256), transforms.TenCrop(224),
        transforms.Lambda(lambda cs: torch.stack([transforms.ToTensor()(c) for c in cs])),
        transforms.Lambda(lambda cs: torch.stack([norm(c) for c in cs]))])


def _single_tf():
    norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    return transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), norm])


# ══════════════════════════════════════════════════════════════════════════════
#  CAM Helpers
# ══════════════════════════════════════════════════════════════════════════════
def _cam(feature_map_np, class_idx):
    """Generate Class Activation Map. feature_map_np: (1024, H, W) numpy array."""
    w  = _cam_weights[class_idx].cpu().numpy()
    fm = np.maximum(feature_map_np, 0)          # ReLU
    c  = np.einsum('c,chw->hw', w, fm)
    c  = np.maximum(c, 0)
    if c.max() > 0: c /= c.max()
    return c


def _overlay(pil, cam, alpha=0.45):
    img = np.array(pil.resize((224,224))).astype(np.float32)
    h   = cv2.applyColorMap(np.uint8(255*cv2.resize(cam,(224,224))), cv2.COLORMAP_JET)
    h   = cv2.cvtColor(h, cv2.COLOR_BGR2RGB).astype(np.float32)
    return Image.fromarray(np.clip(h*alpha + img*(1-alpha), 0, 255).astype(np.uint8))


# ══════════════════════════════════════════════════════════════════════════════
#  Chart Builders
# ══════════════════════════════════════════════════════════════════════════════
def _prob_chart(probs, threshold=0.5):
    idx  = np.argsort(probs)
    vals = probs[idx]
    nms  = [CLASS_NAMES[i] for i in idx]

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)

    colors = [HIGH if v >= threshold else (MED if v >= threshold*0.6 else '#2563eb') for v in vals]
    bars   = ax.barh(range(N_CLASSES), vals, color=colors, height=0.68, edgecolor='none', zorder=3)

    ax.xaxis.grid(True, color='#1e3a5f', linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(threshold, color=MED, lw=1.8, ls='--', alpha=0.9, zorder=4)
    ax.text(threshold+0.008, -0.9, f'threshold={threshold:.2f}', color=MED, fontsize=8)

    ax.set_yticks(range(N_CLASSES))
    ax.set_yticklabels(nms, color=TEXT, fontsize=10.5, fontweight='500')
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(['0','0.25','0.50','0.75','1.00'], color=MUTED, fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel('Probability Score', color=MUTED, fontsize=10, labelpad=8)

    for bar, v in zip(bars, vals):
        ax.text(v+0.013, bar.get_y()+bar.get_height()/2,
                f'{v:.3f}', va='center', ha='left',
                color=TEXT if v>0.06 else MUTED, fontsize=9, fontweight='bold', zorder=5)

    patches = [
        mpatches.Patch(color=HIGH, label=f'High risk  (≥ {threshold:.2f})'),
        mpatches.Patch(color=MED,  label=f'Moderate  (≥ {threshold*0.6:.2f})'),
        mpatches.Patch(color='#2563eb', label='Low risk'),
    ]
    ax.legend(handles=patches, loc='lower right', facecolor=MID,
              edgecolor='#2d3f5e', labelcolor=TEXT, fontsize=9, framealpha=0.9)

    for sp in ax.spines.values(): sp.set_edgecolor('#1e3a5f')
    ax.set_title('Disease Probability Scores', color=TEXT, fontsize=14, fontweight='bold', pad=14)
    plt.tight_layout(pad=1.5)
    return fig


def _risk_gauge(probs):
    """Donut chart showing overall weighted risk score."""
    score     = float(np.dot(probs, SEVERITY_W) / SEVERITY_W.sum())
    high_n    = int((probs >= 0.5).sum())
    pct       = int(score * 100)

    if score >= 0.5:   label, color, ring = 'HIGH RISK',   HIGH, '#7f1d1d'
    elif score >= 0.3: label, color, ring = 'MODERATE',    MED,  '#78350f'
    else:               label, color, ring = 'LOW RISK',    LOW,  '#164e63'

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect('equal')

    # Background donut
    ax.pie([1], colors=[ring],  radius=1.0,  startangle=90,
           wedgeprops=dict(width=0.28, edgecolor=BG, linewidth=3))
    # Score arc
    ax.pie([score, 1-score], colors=[color, '#1e293b'], radius=1.0, startangle=90,
           wedgeprops=dict(width=0.28, edgecolor=BG, linewidth=3), counterclock=False)

    ax.text(0, 0.12, f'{pct}%', ha='center', va='center',
            fontsize=30, fontweight='800', color=color)
    ax.text(0, -0.18, label, ha='center', va='center',
            fontsize=11, fontweight='700', color=TEXT)
    ax.text(0, -0.42, f'{high_n} flagged', ha='center', va='center',
            fontsize=9, color=MUTED)

    ax.set_title('Overall Risk Score', color=TEXT, fontsize=12,
                 fontweight='bold', pad=10)
    plt.tight_layout(pad=0.5)
    return fig


def _top3_cams(pil, probs, feature_map_np):
    """Side-by-side CAM overlays for top-3 predicted diseases."""
    top3 = np.argsort(probs)[::-1][:3]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.patch.set_facecolor(BG)

    for ax, idx in zip(axes, top3):
        c   = _cam(feature_map_np, idx)
        ovl = _overlay(pil, c)
        ax.imshow(ovl)
        ax.axis('off')
        p  = probs[idx]
        tc = HIGH if p>=0.5 else (MED if p>=0.3 else LOW)
        ax.set_title(
            f'{CLASS_NAMES[idx]}\nprob: {p:.4f}',
            color=tc, fontsize=11, fontweight='bold', pad=8)
        for sp in ax.spines.values(): sp.set_edgecolor('#1e3a5f')

    plt.suptitle('Top-3 Disease Localization Heatmaps',
                 color=TEXT, fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout(pad=1.5)
    return fig


def _all_cams_figure(pil, probs, feature_map_np):
    fig = plt.figure(figsize=(22, 22))
    fig.patch.set_facecolor(BG)
    for i in range(N_CLASSES):
        ax = fig.add_subplot(4, 4, i+1)
        ax.set_facecolor(CARD)
        ax.imshow(_overlay(pil, _cam(feature_map_np, i)))
        ax.axis('off')
        p  = probs[i]
        tc = HIGH if p>=0.5 else (MED if p>=0.3 else LOW)
        ax.set_title(f'{"● " if p>=0.5 else ""}{CLASS_NAMES[i]}\n{p:.3f}',
                     color=tc, fontsize=9.5, fontweight='bold', pad=5)
    ax16 = fig.add_subplot(4, 4, 16)
    ax16.set_facecolor(MID); ax16.axis('off')
    for j, (txt, col, sz) in enumerate([
        ('SUMMARY', TEXT,13), ('',TEXT,1),
        (f'🔴  High: {(probs>=0.5).sum()}', HIGH,11),
        (f'🟡  Mod:  {((probs>=0.3)&(probs<0.5)).sum()}', MED,11),
        (f'🟢  Low:  {(probs<0.3).sum()}', LOW,11),
        ('',TEXT,1),
        (f'Mean: {probs.mean():.3f}', MUTED,10),
        (f'Max:  {probs.max():.3f}',  MUTED,10),
    ]):
        ax16.text(0.5, 0.92-j*0.11, txt, transform=ax16.transAxes,
                  color=col, fontsize=sz, fontweight='bold', ha='center', va='top')
    plt.suptitle('Class Activation Maps — All 14 Diseases',
                 color=TEXT, fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0,0,1,0.985], pad=1.5)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  CSV Export
# ══════════════════════════════════════════════════════════════════════════════
def _make_csv(probs, threshold):
    """Write results to a temp CSV file and return its path."""
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.csv',
                                     delete=False, newline='', encoding='utf-8')
    writer = csv.writer(tmp)
    writer.writerow(['Disease', 'Probability', 'Risk Level', 'Description'])
    for i, (name, prob) in enumerate(zip(CLASS_NAMES, probs)):
        if prob >= threshold:   risk = 'High'
        elif prob >= threshold*0.6: risk = 'Moderate'
        else:                    risk = 'Low'
        writer.writerow([name, f'{prob:.6f}', risk, DISEASE_INFO[name]])
    writer.writerow([])
    writer.writerow(['Threshold', threshold])
    writer.writerow(['Overall Risk Score', f'{float(np.dot(probs, SEVERITY_W)/SEVERITY_W.sum()):.4f}'])
    tmp.close()
    return tmp.name


# ══════════════════════════════════════════════════════════════════════════════
#  Summary Markdown
# ══════════════════════════════════════════════════════════════════════════════
def _risk_bar_emoji(prob, threshold):
    filled = int(prob * 28)
    if prob>=threshold: c='🟥'
    elif prob>=threshold*0.6: c='🟨'
    else: c='🟦'
    return c*filled + '⬛'*(28-filled)


def _build_summary(probs, threshold):
    device_str = 'GPU (CUDA)' if (_device and _device.type=='cuda') else 'CPU'
    top5  = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:5]
    high  = [(CLASS_NAMES[i], p) for i,p in enumerate(probs) if p>=threshold]
    mod   = [(CLASS_NAMES[i], p) for i,p in enumerate(probs) if threshold*0.6<=p<threshold]
    score = float(np.dot(probs, SEVERITY_W)/SEVERITY_W.sum())

    if score >= 0.5:   risk_label = '🔴 HIGH RISK'
    elif score >= 0.3: risk_label = '🟡 MODERATE RISK'
    else:               risk_label = '🟢 LOW RISK'

    md = f"""<div class="result-card">

## 🩺 Analysis Complete

<div class="stat-row">
<span class="stat-chip chip-blue">🖥 {device_str}</span>
<span class="stat-chip chip-purple">🧬 DenseNet-121</span>
<span class="stat-chip chip-teal">⚡ 10-Crop Ensemble</span>
<span class="stat-chip chip-rose">🎚 Threshold: {threshold:.2f}</span>
</div>

<div class="risk-banner {'risk-high' if score>=0.5 else ('risk-med' if score>=0.3 else 'risk-low')}">
{risk_label} &nbsp;·&nbsp; Score: <strong>{score:.3f}</strong> &nbsp;·&nbsp; Flagged: <strong>{len(high)}/{N_CLASSES}</strong> diseases
</div>

---

### 🏆 Top 5 Predictions

| Rank | Disease | Probability | Risk | Description |
|:----:|:--------|:-----------:|:----:|:------------|
"""
    for rank, (idx, prob) in enumerate(top5, 1):
        if prob>=threshold:       e,r = '🔴','HIGH'
        elif prob>=threshold*0.6: e,r = '🟡','MODERATE'
        else:                      e,r = '🟢','LOW'
        md += f"| **{rank}** | {CLASS_NAMES[idx]} | `{prob:.4f}` | {e} {r} | {DISEASE_INFO[CLASS_NAMES[idx]]} |\n"

    md += "\n---\n\n"

    if high:
        md += f"### 🔴 High Risk Findings (≥ {threshold:.2f})\n\n"
        for name, prob in sorted(high, key=lambda x: x[1], reverse=True):
            bar = _risk_bar_emoji(prob, threshold)
            md += f"**{name}** &nbsp; `{prob:.4f}`\n\n`{bar}`\n\n> _{DISEASE_INFO[name]}_\n\n"
    else:
        md += f"### ✅ No High-Risk Findings (threshold: {threshold:.2f})\n\n> No disease exceeded the risk threshold.\n\n"

    if mod:
        md += f"### 🟡 Moderate Findings ({threshold*0.6:.2f} – {threshold:.2f})\n\n"
        for name, prob in sorted(mod, key=lambda x: x[1], reverse=True):
            md += f"- **{name}** `{prob:.4f}` — {DISEASE_INFO[name]}\n"
        md += "\n"

    md += f"""---

#### 📈 Statistics

| Metric | Value |
|:-------|------:|
| Weighted risk score | `{score:.4f}` |
| Mean probability    | `{probs.mean():.4f}` |
| Max probability     | `{probs.max():.4f}` |
| High-risk count     | `{len(high)} / 14` |
| Active threshold    | `{threshold:.2f}` |

---

> ⚠️ **Research Tool Only** — Not a certified diagnostic device. Consult a qualified
> radiologist or physician before making any medical decisions.
>
> _CheXNet · DenseNet-121 · ChestX-ray14 · Mean AUROC 0.847_

</div>"""
    return md


def _placeholder():
    return """<div class="placeholder-card">

## 👆 Upload a Chest X-Ray to Begin

**What you'll get:**
- 📊 Probability scores for 14 thoracic diseases
- 🔥 Class activation heatmaps (which region triggered the prediction)
- 🗺 All-14-disease localization grid
- 📊 Overall risk gauge score
- 📥 Downloadable CSV report

---

**Supported formats:** JPG · PNG · BMP · TIFF

**Best results with:** Frontal-view (PA or AP) chest radiographs

**Tip:** Use the Enhancement sliders on the left to improve low-contrast images before analysis.

---

> ⚠️ _Research tool only — not for clinical use_

</div>"""


# ══════════════════════════════════════════════════════════════════════════════
#  Core Predict + Update Functions
# ══════════════════════════════════════════════════════════════════════════════
def run_inference(image, brightness, contrast, threshold):
    """Full inference pipeline. Returns all outputs + state."""
    if image is None:
        return None, None, None, None, None, None, None, None, _placeholder()
    if _model is None:
        return None, None, None, None, None, None, None, None, "❌ Model not loaded."

    pil = Image.fromarray(image).convert('RGB')
    pil = enhance_image(pil, brightness, contrast)

    # TenCrop probabilities
    inp = _tencrop_tf()(pil).unsqueeze(0).to(_device)
    _feature_maps.clear()
    with torch.no_grad():
        bs, nc, c, h, w = inp.size()
        out   = _model(inp.view(-1,c,h,w))
        probs = out.view(bs,nc,-1).mean(1).squeeze().cpu().numpy()

    # Single crop for feature map
    _feature_maps.clear()
    with torch.no_grad():
        _ = _model(_single_tf()(pil).unsqueeze(0).to(_device))
    fm_np = _feature_maps[0].squeeze(0).cpu().numpy()   # (1024,H,W)

    # Build all charts
    prob_fig  = _prob_chart(probs, threshold)
    gauge_fig = _risk_gauge(probs)
    top3_fig  = _top3_cams(pil, probs, fm_np)
    all_fig   = _all_cams_figure(pil, probs, fm_np)
    summary   = _build_summary(probs, threshold)
    csv_path  = _make_csv(probs, threshold)

    # Enhanced preview as numpy
    preview_np = np.array(pil)

    return (prob_fig, gauge_fig, top3_fig, all_fig,
            summary, csv_path, probs.tolist(), fm_np.tolist(), preview_np)


def update_threshold(probs_list, fm_list, pil_np, threshold):
    """Re-render charts/summary when threshold slider changes (no re-inference)."""
    if probs_list is None:
        return None, None, None, _placeholder()
    probs     = np.array(probs_list)
    fm_np     = np.array(fm_list)
    pil       = Image.fromarray(pil_np).convert('RGB')
    prob_fig  = _prob_chart(probs, threshold)
    gauge_fig = _risk_gauge(probs)
    summary   = _build_summary(probs, threshold)
    csv_path  = _make_csv(probs, threshold)
    return prob_fig, gauge_fig, summary, csv_path


def get_example_images():
    """Return list of example image paths from localization/ folder."""
    loc_dir = './localization'
    if not os.path.isdir(loc_dir):
        return []
    exts = {'.png', '.jpg', '.jpeg'}
    return [os.path.join(loc_dir, f)
            for f in os.listdir(loc_dir)
            if os.path.splitext(f)[1].lower() in exts]


# ══════════════════════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════════════════════
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { box-sizing: border-box; }
.gradio-container {
    background: #080e1c !important;
    font-family: 'Inter', system-ui, sans-serif !important;
    min-height: 100vh;
}
.main { max-width: 1500px !important; margin: 0 auto; }

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 2.4rem 1rem 1.4rem;
    background: radial-gradient(ellipse 80% 50% at 50% -5%,
                  rgba(99,102,241,0.22) 0%, transparent 70%);
    border-bottom: 1px solid rgba(99,102,241,0.15);
    margin-bottom: 1.4rem;
}
.hero-title {
    font-size: 3.2rem; font-weight: 800; letter-spacing: -1.5px; line-height: 1.1;
    background: linear-gradient(135deg, #818cf8 0%, #c084fc 40%, #f472b6 80%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    margin: 0 0 0.35rem;
}
.hero-sub { color: #94a3b8; font-size: 0.98rem; margin: 0 0 1.1rem; line-height: 1.5; }
.hero-sub strong { color: #818cf8; }

/* ── Metrics ── */
.metrics { display:flex; justify-content:center; gap:8px; flex-wrap:wrap; margin-bottom:1.1rem; }
.metric-chip {
    display:inline-flex; align-items:center; gap:5px;
    background:rgba(30,41,59,0.9); border:1px solid rgba(99,102,241,0.25);
    border-radius:100px; padding:4px 13px; font-size:0.8rem; font-weight:600; color:#c7d2fe;
}
.metric-chip .val { color:#a78bfa; }

/* ── Disease badges ── */
.badge-strip { display:flex; flex-wrap:wrap; gap:5px; justify-content:center; max-width:950px; margin:0 auto; }
.d-badge {
    background:rgba(99,102,241,0.1); border:1px solid rgba(99,102,241,0.22);
    color:#a5b4fc; padding:2px 10px; border-radius:20px; font-size:0.73rem; font-weight:500;
}

/* ── Warning ── */
.warning-bar {
    background:linear-gradient(90deg,rgba(245,158,11,0.12),rgba(245,158,11,0.06));
    border:1px solid rgba(245,158,11,0.28); border-radius:10px;
    padding:9px 16px; color:#fbbf24; font-size:0.86rem; font-weight:500;
    text-align:center; max-width:920px; margin:0 auto 1.4rem; display:block;
}

/* ── Panel title ── */
.panel-title {
    font-size:0.75rem; font-weight:700; text-transform:uppercase;
    letter-spacing:1.5px; color:#475569; margin-bottom:0.7rem;
}

/* ── Upload ── */
.upload-wrap .wrap {
    border:2px dashed rgba(99,102,241,0.35) !important;
    background:rgba(15,23,42,0.7) !important;
    border-radius:14px !important; min-height:220px !important; transition:all 0.25s !important;
}
.upload-wrap .wrap:hover {
    border-color:rgba(129,140,248,0.75) !important;
    background:rgba(30,41,88,0.65) !important;
    box-shadow:0 0 28px rgba(99,102,241,0.14) !important;
}

/* ── Sliders ── */
.gradio-slider input[type=range] { accent-color: #818cf8 !important; }
.gradio-slider .label-wrap { color: #94a3b8 !important; font-size: 0.85rem !important; font-weight: 600 !important; }

/* ── Analyze Button ── */
#analyze-btn {
    background: linear-gradient(135deg, #4f46e5, #7c3aed, #a855f7) !important;
    border: none !important; border-radius: 12px !important;
    font-size: 1.06rem !important; font-weight: 700 !important; color: white !important;
    padding: 14px 20px !important; width: 100%;
    box-shadow: 0 4px 22px rgba(99,102,241,0.42) !important;
    transition: all 0.22s ease !important; letter-spacing: 0.3px;
}
#analyze-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 34px rgba(99,102,241,0.62) !important;
}
#analyze-btn:active { transform: translateY(0) !important; }

/* ── Clear Button ── */
#clear-btn {
    background: rgba(244,63,94,0.1) !important;
    border: 1px solid rgba(244,63,94,0.32) !important;
    color: #f87171 !important; border-radius: 12px !important;
    font-weight: 600 !important; transition: all 0.2s !important;
}
#clear-btn:hover { background: rgba(244,63,94,0.18) !important; border-color: rgba(244,63,94,0.55) !important; }

/* ── Info Cards ── */
.info-grid { display:grid; grid-template-columns:1fr 1fr; gap:7px; margin-top:1rem; }
.info-card {
    background:rgba(15,23,42,0.85); border:1px solid rgba(99,102,241,0.14);
    border-radius:10px; padding:9px 11px; font-size:0.82rem;
}
.info-card .label { color:#475569; font-weight:600; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.7px; }
.info-card .value { color:#c7d2fe; font-weight:700; font-size:0.98rem; margin-top:2px; }

/* ── Tabs ── */
.tabs > .tab-nav {
    background:rgba(13,20,40,0.9) !important; border-bottom:1px solid rgba(99,102,241,0.18) !important;
    border-radius:12px 12px 0 0 !important; padding:5px !important; gap:3px !important;
}
.tabs > .tab-nav > button {
    color:#64748b !important; font-weight:600 !important; font-size:0.88rem !important;
    border-radius:8px !important; padding:7px 14px !important; transition:all 0.2s !important;
}
.tabs > .tab-nav > button.selected {
    background:rgba(99,102,241,0.22) !important; color:#a5b4fc !important;
    border-bottom:2px solid #818cf8 !important;
}
.tabs > .tab-nav > button:hover:not(.selected) {
    background:rgba(99,102,241,0.1) !important; color:#94a3b8 !important;
}

/* ── Result markdown ── */
.result-card { color:#e2e8f0 !important; }
.result-card table { width:100%; border-collapse:collapse; }
.result-card th {
    background:rgba(99,102,241,0.14); color:#a5b4fc;
    padding:7px 11px; font-size:0.83rem; border-bottom:1px solid rgba(99,102,241,0.22);
}
.result-card td { padding:6px 11px; border-bottom:1px solid rgba(30,41,59,0.7); font-size:0.88rem; color:#cbd5e1; }
.result-card code { background:rgba(99,102,241,0.14); color:#a5b4fc; padding:2px 6px; border-radius:5px; font-size:0.83rem; }
.stat-row { display:flex; gap:7px; flex-wrap:wrap; margin:8px 0; }
.stat-chip { padding:3px 11px; border-radius:100px; font-size:0.78rem; font-weight:600; }
.chip-blue   { background:rgba(59,130,246,0.16); color:#93c5fd; border:1px solid rgba(59,130,246,0.28); }
.chip-purple { background:rgba(139,92,246,0.16); color:#c4b5fd; border:1px solid rgba(139,92,246,0.28); }
.chip-teal   { background:rgba(20,184,166,0.16); color:#5eead4; border:1px solid rgba(20,184,166,0.28); }
.chip-rose   { background:rgba(244,63,94,0.16);  color:#fda4af; border:1px solid rgba(244,63,94,0.28); }

/* ── Risk banner ── */
.risk-banner {
    padding:8px 16px; border-radius:9px; margin:10px 0;
    font-size:0.9rem; font-weight:600; text-align:center;
}
.risk-high { background:rgba(244,63,94,0.14); border:1px solid rgba(244,63,94,0.35); color:#fda4af; }
.risk-med  { background:rgba(245,158,11,0.14); border:1px solid rgba(245,158,11,0.35); color:#fcd34d; }
.risk-low  { background:rgba(34,211,238,0.12); border:1px solid rgba(34,211,238,0.3);  color:#67e8f9; }

.placeholder-card { color:#94a3b8 !important; }
.placeholder-card h2 { color:#c7d2fe !important; }

/* ── Footer ── */
.footer {
    text-align:center; padding:1.8rem 1rem;
    border-top:1px solid rgba(99,102,241,0.11); margin-top:1.5rem;
    color:#334155; font-size:0.82rem;
}
.footer a { color:#4f46e5; text-decoration:none; }
.footer a:hover { color:#818cf8; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width:5px; }
::-webkit-scrollbar-track { background:#080e1c; }
::-webkit-scrollbar-thumb { background:#1e3a5f; border-radius:3px; }
"""


# ══════════════════════════════════════════════════════════════════════════════
#  UI Builder
# ══════════════════════════════════════════════════════════════════════════════
def build_ui():
    examples = get_example_images()

    with gr.Blocks(css=CSS, title="CheXNet — AI Chest X-Ray Analyzer",
                   theme=gr.themes.Base(primary_hue="indigo",
                                        secondary_hue="purple",
                                        neutral_hue="slate")) as demo:

        # ── State ──────────────────────────────────────────────────────────────
        probs_state  = gr.State(None)   # list of 14 floats
        fm_state     = gr.State(None)   # flattened feature-map list
        preview_state = gr.State(None)  # enhanced PIL as numpy

        # ── Hero ──────────────────────────────────────────────────────────────
        gr.HTML("""
        <div class="hero">
          <h1 class="hero-title">🫁 CheXNet</h1>
          <p class="hero-sub">
            AI-Powered Chest X-Ray Analysis &nbsp;·&nbsp;
            <strong>DenseNet-121</strong> &nbsp;·&nbsp;
            14 Thoracic Diseases &nbsp;·&nbsp; Class Activation Maps
          </p>
          <div class="metrics">
            <div class="metric-chip">🎯 AUROC <span class="val">0.847</span></div>
            <div class="metric-chip">🖼 <span class="val">112K</span> Training Images</div>
            <div class="metric-chip">🧬 <span class="val">14</span> Disease Classes</div>
            <div class="metric-chip">⚡ 10-Crop Ensemble</div>
            <div class="metric-chip">🔥 CAM Localization</div>
          </div>
          <div class="badge-strip">
            <span class="d-badge">Atelectasis</span><span class="d-badge">Cardiomegaly</span>
            <span class="d-badge">Effusion</span><span class="d-badge">Infiltration</span>
            <span class="d-badge">Mass</span><span class="d-badge">Nodule</span>
            <span class="d-badge">Pneumonia</span><span class="d-badge">Pneumothorax</span>
            <span class="d-badge">Consolidation</span><span class="d-badge">Edema</span>
            <span class="d-badge">Emphysema</span><span class="d-badge">Fibrosis</span>
            <span class="d-badge">Pleural Thickening</span><span class="d-badge">Hernia</span>
          </div>
        </div>
        <div class="warning-bar">
          ⚠️ <strong>Research Tool Only</strong> — Not a certified clinical diagnostic system.
          Results must not be used for medical decisions without professional evaluation.
        </div>""")

        # ── Main Layout ────────────────────────────────────────────────────────
        with gr.Row(equal_height=False):

            # ── LEFT COLUMN ────────────────────────────────────────────────────
            with gr.Column(scale=4, min_width=300):
                gr.HTML('<p class="panel-title">📤 Upload Image</p>')
                img_input = gr.Image(type="numpy", label="", elem_classes="upload-wrap",
                                     height=240, show_label=False)

                # Example images
                if examples:
                    gr.HTML('<p class="panel-title" style="margin-top:0.8rem">🖼 Example Images</p>')
                    gr.Examples(examples=examples, inputs=img_input,
                                label="", examples_per_page=4)

                gr.HTML('<p class="panel-title" style="margin-top:1rem">🌟 Image Enhancement</p>')
                brightness_sl = gr.Slider(0.5, 2.0, value=1.0, step=0.05,
                                          label="Brightness", interactive=True)
                contrast_sl   = gr.Slider(0.5, 2.0, value=1.0, step=0.05,
                                          label="Contrast", interactive=True)

                gr.HTML('<p class="panel-title" style="margin-top:1rem">🎚 Risk Threshold</p>')
                threshold_sl  = gr.Slider(0.1, 0.9, value=0.5, step=0.05,
                                          label="Decision Threshold", interactive=True)
                gr.HTML('<p style="color:#475569;font-size:0.77rem;margin-top:-6px">'
                        'Change threshold to instantly update charts — no re-inference needed.</p>')

                with gr.Row():
                    analyze_btn = gr.Button("🔍  Analyze X-Ray", elem_id="analyze-btn", variant="primary")
                    clear_btn   = gr.Button("✕ Clear", elem_id="clear-btn")

                # Info grid
                gr.HTML("""
                <div class="info-grid">
                  <div class="info-card"><div class="label">Architecture</div><div class="value">DenseNet-121</div></div>
                  <div class="info-card"><div class="label">Mean AUROC</div><div class="value">0.847</div></div>
                  <div class="info-card"><div class="label">Dataset</div><div class="value">ChestX-ray14</div></div>
                  <div class="info-card"><div class="label">Classes</div><div class="value">14 Diseases</div></div>
                </div>
                <div style="margin-top:1rem">
                  <p class="panel-title">🔗 Resources</p>
                  <div style="display:flex;flex-direction:column;gap:5px">
                    <a href="https://nihcc.app.box.com/v/ChestXray-NIHCC" target="_blank"
                       style="color:#818cf8;font-size:0.82rem;text-decoration:none">📦 NIH ChestX-ray14 Dataset</a>
                    <a href="https://github.com/arnoweng/CheXNet" target="_blank"
                       style="color:#818cf8;font-size:0.82rem;text-decoration:none">💻 GitHub Repository</a>
                    <a href="https://arxiv.org/abs/1711.05225" target="_blank"
                       style="color:#818cf8;font-size:0.82rem;text-decoration:none">📄 Original CheXNet Paper</a>
                  </div>
                </div>""")

            # ── RIGHT COLUMN ───────────────────────────────────────────────────
            with gr.Column(scale=9, min_width=560):
                with gr.Tabs():

                    with gr.Tab("📋  Report"):
                        summary_out  = gr.Markdown(value=_placeholder(), elem_classes="result-card")
                        download_btn = gr.Button("📥  Download CSV Report",
                                                 variant="secondary", size="sm")
                        download_out = gr.File(label="", visible=False)

                    with gr.Tab("📊  Probabilities"):
                        prob_out = gr.Plot(show_label=False)

                    with gr.Tab("📡  Risk Gauge"):
                        with gr.Row():
                            with gr.Column():
                                gauge_out = gr.Plot(show_label=False)
                            with gr.Column():
                                gr.HTML("""
                                <div style="padding:1.5rem;color:#94a3b8;font-size:0.88rem;line-height:1.8">
                                  <h3 style="color:#c7d2fe;margin:0 0 0.8rem">How is the Risk Score calculated?</h3>
                                  <p>The <strong style="color:#a5b4fc">Overall Risk Score</strong> is a
                                  weighted combination of all 14 disease probabilities, where each disease
                                  is weighted by its approximate clinical severity:</p>
                                  <ul style="margin-top:0.5rem;">
                                    <li>🔴 Pneumothorax — highest weight (0.95)</li>
                                    <li>🔴 Mass / Pneumonia / Edema — high (0.85–0.90)</li>
                                    <li>🟡 Consolidation / Fibrosis — moderate</li>
                                    <li>🟢 Hernia / Infiltration — lower weight</li>
                                  </ul>
                                  <p style="margin-top:0.8rem">
                                  <strong style="color:#f43f5e">≥ 0.50</strong> = High Risk &nbsp;
                                  <strong style="color:#f59e0b">≥ 0.30</strong> = Moderate &nbsp;
                                  <strong style="color:#22d3ee">&lt; 0.30</strong> = Low Risk
                                  </p>
                                </div>""")

                    with gr.Tab("🔥  Top-3 Heatmaps"):
                        top3_out = gr.Plot(show_label=False)
                        gr.HTML("""<p style="color:#64748b;font-size:0.82rem;padding:4px 8px">
                        Side-by-side Class Activation Maps for the top 3 predicted diseases.
                        Hot (red/orange) regions indicate where the model focused its attention.</p>""")

                    with gr.Tab("🗺  All 14 Disease Maps"):
                        allcam_out = gr.Plot(show_label=False)

        # ── Footer ──────────────────────────────────────────────────────────────
        gr.HTML("""
        <div class="footer">
          <strong style="color:#475569">CheXNet</strong> &nbsp;·&nbsp;
          PyTorch reimplementation of Stanford CheXNet &nbsp;·&nbsp;
          DenseNet-121 &nbsp;·&nbsp; NIH ChestX-ray14 &nbsp;&nbsp;
          <a href="https://github.com/arnoweng/CheXNet">GitHub</a> &nbsp;·&nbsp;
          <a href="https://arxiv.org/abs/1711.05225">Paper (arXiv)</a> &nbsp;·&nbsp;
          <a href="https://stanfordmlgroup.github.io/projects/chexnet/">Stanford Project</a>
          <br><br>Machine Intelligence Lab, Peking University &nbsp;·&nbsp; Prof. Yadong Mu
        </div>""")

        # ── Events ──────────────────────────────────────────────────────────────

        # Full inference
        analyze_btn.click(
            fn=run_inference,
            inputs=[img_input, brightness_sl, contrast_sl, threshold_sl],
            outputs=[prob_out, gauge_out, top3_out, allcam_out,
                     summary_out, download_out,
                     probs_state, fm_state, preview_state],
            show_progress="full",
        )

        # Threshold slider — instant update, no re-inference
        threshold_sl.change(
            fn=update_threshold,
            inputs=[probs_state, fm_state, preview_state, threshold_sl],
            outputs=[prob_out, gauge_out, summary_out, download_out],
        )

        # CSV download button
        def show_download(f):
            return gr.File(value=f, visible=True) if f else gr.File(visible=False)

        download_btn.click(fn=show_download, inputs=[download_out], outputs=[download_out])

        # Clear everything
        clear_btn.click(
            fn=lambda: (None,)*5 + (None, None, None, None, _placeholder()),
            outputs=[img_input, prob_out, gauge_out, top3_out, allcam_out,
                     probs_state, fm_state, preview_state, download_out, summary_out],
        )

    return demo


# ══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=" * 55)
    print("  🫁  CheXNet — Full Feature Web Application")
    print("=" * 55)
    if not load_model():
        print("\n[ERROR] Could not load model. Exiting.")
        exit(1)
    build_ui().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True,
    )
