"""
segmentation.py
----------------
Stage 4 of the pipeline (docs/ROADMAP.md): pixel-precise defect segmentation.
Given the mask, ml/models/severity.py computes crack length/width, corrosion
coverage %, pore count/size distribution, etc.

A compact from-scratch U-Net (no extra dependency beyond torch/torchvision)
predicting a single-channel binary defect mask. Swap in
`segmentation_models_pytorch` for a pretrained-encoder U-Net if you want a
stronger backbone -- the training loop and I/O contract are unchanged.

Run:
    python -m ml.models.segmentation --data ../dataset --epochs 25
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _conv_block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Standard encoder-decoder U-Net with skip connections.
    Input: (B, 3, H, W) -> Output: (B, 1, H, W) logits (sigmoid outside)."""

    def __init__(self, base_channels: int = 32):
        super().__init__()
        c = base_channels
        self.enc1 = _conv_block(3, c)
        self.enc2 = _conv_block(c, c * 2)
        self.enc3 = _conv_block(c * 2, c * 4)
        self.enc4 = _conv_block(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = _conv_block(c * 8, c * 16)

        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2)
        self.dec4 = _conv_block(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = _conv_block(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = _conv_block(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = _conv_block(c * 2, c)

        self.out_conv = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)  # logits


class DiceBCELoss(nn.Module):
    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = (2 * intersection + 1e-6) / (union + 1e-6)
        return bce + (1 - dice.mean())


class SegmentationDataset(Dataset):
    """Pairs <split>/images/<name>.png with <split>/masks/<name>.png,
    matching the layout produced by ml/data/synthetic_generator.py."""

    def __init__(self, root: str, split: str, img_size: int = 224, train: bool = False):
        self.img_dir = Path(root) / split / "images"
        self.mask_dir = Path(root) / split / "masks"
        self.files = sorted(self.img_dir.glob("*.png"))
        self.img_size = img_size
        self.train = train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert("RGB").resize((self.img_size, self.img_size))
        mask_path = self.mask_dir / path.name
        mask = Image.open(mask_path).convert("L").resize((self.img_size, self.img_size))

        img_arr = np.asarray(img, dtype=np.float32) / 255.0
        mask_arr = (np.asarray(mask, dtype=np.float32) > 127).astype(np.float32)

        if self.train and np.random.rand() < 0.5:
            img_arr = np.fliplr(img_arr).copy()
            mask_arr = np.fliplr(mask_arr).copy()
        if self.train and np.random.rand() < 0.5:
            img_arr = np.flipud(img_arr).copy()
            mask_arr = np.flipud(mask_arr).copy()

        img_t = torch.from_numpy(img_arr).permute(2, 0, 1)
        mask_t = torch.from_numpy(mask_arr).unsqueeze(0)
        return img_t, mask_t


def iou_score(logits, target, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold).float()
    intersection = (preds * target).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    return ((intersection + 1e-6) / (union + 1e-6)).mean().item()


def train(data_dir: str, epochs: int = 25, batch_size: int = 16, lr: float = 1e-3,
          out_dir: str = "../checkpoints", device: str | None = None):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to train segmentation. pip install torch torchvision")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = SegmentationDataset(data_dir, "train", train=True)
    val_ds = SegmentationDataset(data_dir, "val", train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = DiceBCELoss()

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    best_iou = 0.0
    history = []
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        model.eval()
        val_iou, n = 0.0, 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                val_iou += iou_score(logits, masks) * imgs.size(0)
                n += imgs.size(0)
        val_iou /= max(n, 1)
        stats = {"epoch": epoch + 1, "train_loss": train_loss / len(train_ds),
                  "val_iou": val_iou, "seconds": round(time.time() - t0, 1)}
        history.append(stats)
        print(json.dumps(stats))

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({"model_state": model.state_dict()}, Path(out_dir) / "segmentation_best.pt")

    with open(Path(out_dir) / "segmentation_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Best val IoU: {best_iou:.4f}. Saved to {out_dir}/segmentation_best.pt")
    return best_iou


def load_segmentation_model(checkpoint_path: str, device: str = "cpu"):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to load the segmentation model.")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = UNet()
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="../checkpoints")
    args = parser.parse_args()
    train(args.data, args.epochs, args.batch_size, args.lr, args.out)
