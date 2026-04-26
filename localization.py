# encoding: utf-8
"""
CheXNet Localization Script
----------------------------
Generates Class Activation Maps (CAMs) for a chest X-ray image,
highlighting the regions that contributed most to each disease prediction.

Usage:
    python localization.py --image path/to/xray.jpg
    python localization.py --image path/to/xray.jpg --class_idx 6   # Pneumonia only
    python localization.py --image path/to/xray.jpg --all_classes    # All 14 diseases

Output:
    Saves heatmap overlay images to ./localization_output/
"""

import os
import re
import argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# ── Constants ─────────────────────────────────────────────────────────────────
CKPT_PATH = 'model.pth.tar'
N_CLASSES = 14
CLASS_NAMES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia'
]
OUTPUT_DIR = './localization_output'

# Global hooks
_feature_maps = []
_cam_weights = None


# ── Model Definition ──────────────────────────────────────────────────────────
class DenseNet121(nn.Module):
    def __init__(self, out_size):
        super().__init__()
        try:
            self.densenet121 = torchvision.models.densenet121(
                weights=torchvision.models.DenseNet121_Weights.DEFAULT
            )
        except AttributeError:
            self.densenet121 = torchvision.models.densenet121(pretrained=True)
        num_ftrs = self.densenet121.classifier.in_features
        self.densenet121.classifier = nn.Sequential(
            nn.Linear(num_ftrs, out_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.densenet121(x)


# ── Hook for Feature Maps ─────────────────────────────────────────────────────
def _hook_fn(module, input, output):
    """Captures the output of the last DenseNet feature layer."""
    _feature_maps.clear()
    _feature_maps.append(output.detach())


# ── Load Model ─────────────────────────────────────────────────────────────────
def load_model(device):
    global _cam_weights

    print("[INFO] Loading model...")
    model = DenseNet121(N_CLASSES).to(device)

    if not os.path.isfile(CKPT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: '{CKPT_PATH}'")

    checkpoint = torch.load(CKPT_PATH, map_location=device)
    state_dict = checkpoint['state_dict']

    # Fix key names for newer torchvision:
    # Old format: denselayer1.norm.1.weight  (saved with old torchvision)
    # New format: denselayer1.norm1.weight   (current torchvision)
    new_sd = {}
    for k, v in state_dict.items():
        k = k.replace('module.', '')              # strip DataParallel prefix
        k = re.sub(r'(norm|conv)\.([12])', r'\1\2', k)  # norm.1 → norm1
        new_sd[k] = v

    model.load_state_dict(new_sd)
    model.eval()

    # Register forward hook on the last DenseNet feature block
    model.densenet121.features.register_forward_hook(_hook_fn)

    # Cache classifier weights for CAM computation: shape (14, 1024)
    _cam_weights = model.densenet121.classifier[0].weight.data
    print("[INFO] Model ready.\n")
    return model


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(image_pil, device):
    """Preprocess a PIL image for the model (single crop for CAM generation)."""
    normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])
    return transform(image_pil).unsqueeze(0).to(device)


def preprocess_tencrop(image_pil, device):
    """TenCrop preprocessing for accurate probability estimation."""
    normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.TenCrop(224),
        transforms.Lambda(lambda crops: torch.stack(
            [transforms.ToTensor()(c) for c in crops])),
        transforms.Lambda(lambda crops: torch.stack(
            [normalize(c) for c in crops]))
    ])
    return transform(image_pil).unsqueeze(0).to(device)


# ── CAM Generation ─────────────────────────────────────────────────────────────
def generate_cam(feature_map, class_idx):
    """
    Compute Class Activation Map for a specific class.

    Args:
        feature_map: Tensor of shape (1024, H, W) — last feature layer output
        class_idx:   int — index of the target class (0–13)

    Returns:
        cam: np.ndarray of shape (H, W), normalized to [0, 1]
    """
    weights = _cam_weights[class_idx].cpu().numpy()   # (1024,)
    fm = torch.relu(feature_map).cpu().numpy()        # (1024, H, W) — apply ReLU

    # Weighted linear combination of feature maps
    cam = np.einsum('c,chw->hw', weights, fm)         # (H, W)

    # ReLU to keep only positive activations
    cam = np.maximum(cam, 0)

    # Normalize to [0, 1]
    if cam.max() > 0:
        cam = cam / cam.max()

    return cam


def overlay_cam(image_pil, cam, alpha=0.45):
    """
    Overlay a CAM heatmap on the original image.

    Args:
        image_pil: PIL Image
        cam:       np.ndarray of shape (H, W), values in [0, 1]
        alpha:     float — heatmap opacity (0=invisible, 1=full)

    Returns:
        PIL Image with heatmap overlay
    """
    img_np = np.array(image_pil.resize((224, 224))).astype(np.float32)
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32)
    overlay = heatmap * alpha + img_np * (1 - alpha)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)


# ── Visualize & Save ──────────────────────────────────────────────────────────
def visualize_single(image_pil, cam, prob, class_idx, save_path):
    """Save a single class CAM visualization."""
    overlay_img = overlay_cam(image_pil, cam)
    class_name = CLASS_NAMES[class_idx]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor('#0f172a')
    fig.suptitle(f'CheXNet Localization — {class_name}  (prob: {prob:.4f})',
                 color='white', fontsize=14, fontweight='bold', y=1.02)

    # Original
    axes[0].imshow(image_pil.resize((224, 224)), cmap='gray')
    axes[0].set_title('Original X-Ray', color='white', fontsize=11)
    axes[0].axis('off')

    # Raw heatmap
    axes[1].imshow(cam, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title('Activation Map', color='white', fontsize=11)
    axes[1].axis('off')

    # Overlay
    axes[2].imshow(overlay_img)
    axes[2].set_title('Overlay', color='white', fontsize=11)
    axes[2].axis('off')

    for ax in axes:
        ax.set_facecolor('#0f172a')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', facecolor='#0f172a',
                dpi=150, format='png')
    plt.close()
    print(f"   Saved → {save_path}")


def visualize_all(image_pil, probs, feature_map, save_dir):
    """Create a grid visualization of all 14 disease CAMs."""
    fig = plt.figure(figsize=(20, 24))
    fig.patch.set_facecolor('#0f172a')
    fig.suptitle('CheXNet — All Disease Localization Maps',
                 color='white', fontsize=18, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.4, wspace=0.3)

    for i in range(N_CLASSES):
        cam = generate_cam(feature_map, i)
        overlay_img = overlay_cam(image_pil, cam)
        ax = fig.add_subplot(gs[i // 4, i % 4])
        ax.imshow(overlay_img)
        color = '#ef4444' if probs[i] > 0.5 else '#94a3b8'
        ax.set_title(f"{CLASS_NAMES[i]}\n{probs[i]:.3f}",
                     color=color, fontsize=9, fontweight='bold')
        ax.axis('off')
        ax.set_facecolor('#0f172a')

    # 15th cell: probability bar chart
    ax_bar = fig.add_subplot(gs[3, 3])
    ax_bar.set_facecolor('#1e293b')
    sorted_idx = np.argsort(probs)
    colors = ['#ef4444' if probs[i] > 0.5 else '#3b82f6' for i in sorted_idx]
    ax_bar.barh(range(N_CLASSES), probs[sorted_idx], color=colors, height=0.6)
    ax_bar.set_yticks(range(N_CLASSES))
    ax_bar.set_yticklabels([CLASS_NAMES[i] for i in sorted_idx],
                           color='white', fontsize=7)
    ax_bar.set_xlabel('Prob', color='white', fontsize=8)
    ax_bar.set_title('Probabilities', color='white', fontsize=9, fontweight='bold')
    ax_bar.axvline(x=0.5, color='#f59e0b', linestyle='--', linewidth=1)
    ax_bar.tick_params(colors='white')
    for spine in ax_bar.spines.values():
        spine.set_edgecolor('#475569')

    save_path = os.path.join(save_dir, 'all_diseases_localization.png')
    plt.savefig(save_path, bbox_inches='tight', facecolor='#0f172a', dpi=120)
    plt.close()
    print(f"   Saved → {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='CheXNet CAM Localization'
    )
    parser.add_argument('--image', required=True,
                        help='Path to chest X-ray image (JPG/PNG)')
    parser.add_argument('--class_idx', type=int, default=None,
                        help='Disease class index (0-13). Default: top prediction.')
    parser.add_argument('--all_classes', action='store_true',
                        help='Generate CAMs for all 14 diseases.')
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")

    model = load_model(device)

    # Load image
    if not os.path.isfile(args.image):
        print(f"[ERROR] Image not found: {args.image}")
        return
    image_pil = Image.open(args.image).convert('RGB')
    basename = os.path.splitext(os.path.basename(args.image))[0]

    # ── Get probabilities with TenCrop ──
    print("[INFO] Running inference...")
    img_tencrop = preprocess_tencrop(image_pil, device)
    with torch.no_grad():
        bs, n_crops, c, h, w = img_tencrop.size()
        output = model(img_tencrop.view(-1, c, h, w))
        probs = output.view(bs, n_crops, -1).mean(1).squeeze().cpu().numpy()

    # ── Get feature maps with single crop ──
    _feature_maps.clear()
    img_single = preprocess(image_pil, device)
    with torch.no_grad():
        _ = model(img_single)
    feature_map = _feature_maps[0].squeeze(0)  # (1024, H, W)

    # ── Print results ──
    print("\n" + "=" * 45)
    print(f"{'Disease':<25} {'Probability':>10}")
    print("=" * 45)
    for name, prob in sorted(zip(CLASS_NAMES, probs), key=lambda x: x[1], reverse=True):
        flag = "⚠️ " if prob > 0.5 else "   "
        print(f"  {flag}{name:<22} {prob:.4f}")
    print("=" * 45)

    if args.all_classes:
        # ── All 14 diseases grid ──
        print("\n[INFO] Generating all 14 CAMs...")
        visualize_all(image_pil, probs, feature_map, OUTPUT_DIR)
    else:
        # ── Single disease ──
        class_idx = args.class_idx if args.class_idx is not None else int(np.argmax(probs))
        print(f"\n[INFO] Generating CAM for: {CLASS_NAMES[class_idx]} (idx={class_idx})")
        cam = generate_cam(feature_map, class_idx)
        save_path = os.path.join(OUTPUT_DIR,
                                 f"{basename}_{CLASS_NAMES[class_idx]}_cam.png")
        visualize_single(image_pil, cam, probs[class_idx], class_idx, save_path)

    print(f"\n✅ Done! Results saved to: {OUTPUT_DIR}/")
    print("⚠️  Research tool only — not for clinical diagnosis.")


if __name__ == '__main__':
    main()
