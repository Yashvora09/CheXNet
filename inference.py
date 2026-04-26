# encoding: utf-8
"""
CheXNet Inference Script
------------------------
Run disease classification on a single chest X-ray image using the
pre-trained model weights (model.pth.tar).

Usage:
    python inference.py --image path/to/xray.jpg

Works on CPU. No dataset download required.
"""

import os
import re
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from PIL import Image

# ── Constants ────────────────────────────────────────────────────────────────
CKPT_PATH = 'model.pth.tar'
N_CLASSES = 14
CLASS_NAMES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia'
]

# ── Model Definition ──────────────────────────────────────────────────────────
class DenseNet121(nn.Module):
    """
    DenseNet-121 with a multi-label sigmoid classifier for 14 thoracic diseases.
    """
    def __init__(self, out_size):
        super(DenseNet121, self).__init__()
        # Use updated weights API (compatible with PyTorch >= 0.13)
        try:
            self.densenet121 = torchvision.models.densenet121(
                weights=torchvision.models.DenseNet121_Weights.DEFAULT
            )
        except AttributeError:
            # Fallback for older torchvision
            self.densenet121 = torchvision.models.densenet121(pretrained=True)

        num_ftrs = self.densenet121.classifier.in_features
        self.densenet121.classifier = nn.Sequential(
            nn.Linear(num_ftrs, out_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.densenet121(x)


# ── Image Preprocessing ───────────────────────────────────────────────────────
def get_transform():
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    return transforms.Compose([
        transforms.Resize(256),
        transforms.TenCrop(224),
        transforms.Lambda(
            lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])
        ),
        transforms.Lambda(
            lambda crops: torch.stack([normalize(crop) for crop in crops])
        )
    ])


# ── Load Model ────────────────────────────────────────────────────────────────
def load_model(device):
    print("\n[INFO] Building model...")
    model = DenseNet121(N_CLASSES).to(device)

    if not os.path.isfile(CKPT_PATH):
        print(f"[ERROR] Checkpoint not found at '{CKPT_PATH}'")
        print("        Make sure 'model.pth.tar' is in the same directory.")
        sys.exit(1)

    print(f"[INFO] Loading checkpoint from '{CKPT_PATH}'...")
    checkpoint = torch.load(CKPT_PATH, map_location=device)

    # Fix key names for newer torchvision:
    # Old format: denselayer1.norm.1.weight  (saved with old torchvision)
    # New format: denselayer1.norm1.weight   (current torchvision)
    state_dict = checkpoint['state_dict']
    new_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace('module.', '')              # strip DataParallel prefix
        k = re.sub(r'(norm|conv)\.([12])', r'\1\2', k)  # norm.1 → norm1
        new_state_dict[k] = v

    model.load_state_dict(new_state_dict)
    model.eval()
    print("[INFO] Model loaded successfully.\n")
    return model


# ── Inference ─────────────────────────────────────────────────────────────────
def predict(image_path, model, device):
    if not os.path.isfile(image_path):
        print(f"[ERROR] Image not found: '{image_path}'")
        sys.exit(1)

    print(f"[INFO] Loading image: {image_path}")
    image = Image.open(image_path).convert('RGB')

    transform = get_transform()
    img_tensor = transform(image).unsqueeze(0).to(device)  # (1, 10, C, H, W)

    with torch.no_grad():
        bs, n_crops, c, h, w = img_tensor.size()
        output = model(img_tensor.view(-1, c, h, w))
        output_mean = output.view(bs, n_crops, -1).mean(1)  # average over 10 crops

    probs = output_mean.squeeze().cpu().numpy()
    return probs


# ── Print Results ─────────────────────────────────────────────────────────────
def print_results(probs):
    print("=" * 45)
    print(f"{'Disease':<25} {'Probability':>10}")
    print("=" * 45)

    results = sorted(zip(CLASS_NAMES, probs), key=lambda x: x[1], reverse=True)
    for name, prob in results:
        bar = '█' * int(prob * 20)
        flag = " ⚠️ " if prob > 0.5 else "    "
        print(f"{name:<25} {prob:>8.4f}  {flag}{bar}")

    print("=" * 45)
    detected = [(n, p) for n, p in results if p > 0.5]
    if detected:
        print(f"\n⚠️  Likely conditions (prob > 0.5):")
        for name, prob in detected:
            print(f"   → {name}: {prob:.4f}")
    else:
        print("\n✅ No conditions above 0.5 threshold detected.")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='CheXNet: Chest X-ray Disease Classification'
    )
    parser.add_argument(
        '--image', type=str, required=True,
        help='Path to the chest X-ray image (JPG/PNG)'
    )
    args = parser.parse_args()

    # Use GPU if available, else CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    model = load_model(device)
    probs = predict(args.image, model, device)
    print_results(probs)


if __name__ == '__main__':
    main()
