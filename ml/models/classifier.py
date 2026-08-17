"""
classifier.py
-------------
Stage 1 of the pipeline (see docs/ROADMAP.md): a baseline defect classifier.

    image -> ResNet18/EfficientNet-B0 (ImageNet-pretrained, fine-tuned) -> class

Classes: normal, crack, scratch, corrosion, porosity

This module defines the model + a `Trainer` class. Run as a script to train:

    python -m ml.models.classifier --data ../dataset --backbone resnet18 --epochs 15

Requires: torch, torchvision (see requirements-ml.txt). Not executed inside
the sandbox this repo was authored in (no GPU / no room for the full CUDA
wheel stack there) -- run this on your own machine or a Colab/cloud GPU box.
The rest of the system (backend, dashboard, severity estimation, synthetic
data) works today without this; this script is what upgrades the backend
from the classical-CV fallback to a real trained deep model.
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
    from torch.utils.data import Dataset, DataLoader
    import torchvision
    from torchvision import transforms
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

CLASSES = ["normal", "crack", "scratch", "corrosion", "porosity"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(backbone: str = "resnet18", num_classes: int = 5, pretrained: bool = True):
    """Factory for the classification backbone. Swap-in EfficientNet-B0 by
    passing backbone='efficientnet_b0'."""
    if backbone == "resnet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        model = torchvision.models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "resnet34":
        weights = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
        model = torchvision.models.resnet34(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "efficientnet_b0":
        weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = torchvision.models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    return model


IMAGE_SUFFIXES = ("*.png", "*.jpg", "*.jpeg", "*.bmp")


def discover_classes(root: str, split: str = "train") -> list[str]:
    """Read the class list off disk instead of hardcoding it.

    Filenames are '<label>_####.ext' and the label is recovered by splitting on
    the LAST underscore, so labels containing underscores (pitted_surface,
    rolled-in_scale) survive. This is what makes the pipeline genuinely
    class-list-agnostic: point it at the 5-class synthetic set or the 6-class
    NEU set and nothing else changes.
    """
    directory = Path(root) / split / "images"
    labels = {p.stem.rsplit("_", 1)[0]
              for pattern in IMAGE_SUFFIXES for p in directory.glob(pattern)}
    if not labels:
        raise FileNotFoundError(f"No images found under {directory}")
    return sorted(labels)


class DefectClassificationDataset(Dataset):
    """Reads the directory layout produced by ml/data/synthetic_generator.py or
    ml/data/prepare_neu.py (see docs/DATASET.md):

        <root>/<split>/images/<label>_####.png
    """

    def __init__(self, root: str, split: str, img_size: int = 224, train: bool = False,
                 classes: list[str] | None = None):
        self.root = Path(root) / split / "images"
        self.files = sorted(p for pattern in IMAGE_SUFFIXES for p in self.root.glob(pattern))
        self.classes = classes if classes is not None else discover_classes(root, split)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.train = train
        aug = [transforms.Resize((img_size, img_size))]
        if train:
            # No vertical flip and only mild rotation: several NEU classes are
            # directional (rolled-in scale runs with the rolling direction), so
            # aggressive orientation augmentation destroys real signal.
            aug += [
                transforms.RandomHorizontalFlip(),
                transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        aug += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        self.transform = transforms.Compose(aug)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        label_name = path.stem.rsplit("_", 1)[0]
        img = Image.open(path).convert("RGB")
        return self.transform(img), self.class_to_idx[label_name]


def train(data_dir: str, backbone: str = "resnet18", epochs: int = 15, batch_size: int = 32,
          lr: float = 1e-4, out_dir: str = "../checkpoints", device: str | None = None,
          img_size: int = 224, num_workers: int = 0):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to train the classifier. pip install torch torchvision")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    classes = discover_classes(data_dir, "train")
    print(f"Classes ({len(classes)}): {', '.join(classes)}", flush=True)

    train_ds = DefectClassificationDataset(data_dir, "train", img_size, train=True, classes=classes)
    val_ds = DefectClassificationDataset(data_dir, "val", img_size, train=False, classes=classes)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    print(f"train={len(train_ds)}  val={len(val_ds)}  device={device}  img_size={img_size}")

    model = build_model(backbone, num_classes=len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # Optional experiment tracking (see docs/ROADMAP.md Phase 7)
    try:
        import mlflow
        mlflow.set_experiment("defect-classifier")
        mlflow_run = mlflow.start_run()
        mlflow.log_params({"backbone": backbone, "epochs": epochs, "lr": lr, "batch_size": batch_size})
        use_mlflow = True
    except ImportError:
        use_mlflow = False

    best_val_acc = 0.0
    best_score = (-1.0, float("-inf"))  # (val_acc, -val_loss)
    history = []
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += imgs.size(0)
        scheduler.step()

        model.eval()
        val_correct, val_total, val_loss = 0, 0, 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += imgs.size(0)

        train_acc = train_correct / max(train_total, 1)
        val_acc = val_correct / max(val_total, 1)
        epoch_stats = {
            "epoch": epoch + 1,
            "train_loss": train_loss / max(train_total, 1),
            "train_acc": train_acc,
            "val_loss": val_loss / max(val_total, 1),
            "val_acc": val_acc,
            "seconds": round(time.time() - t0, 1),
        }
        history.append(epoch_stats)
        print(json.dumps(epoch_stats), flush=True)
        if use_mlflow:
            mlflow.log_metrics({"train_acc": train_acc, "val_acc": val_acc}, step=epoch)

        # Select on (accuracy, then lower loss). On an easy dataset validation
        # accuracy saturates at 1.0 within a couple of epochs, and a strict
        # `val_acc > best` would then freeze the *first* epoch that touched
        # 1.0 -- the least-trained model of the run. Loss keeps falling after
        # accuracy stops moving, so it breaks the tie in the right direction.
        score = (val_acc, -epoch_stats["val_loss"])
        if score > best_score:
            best_score = score
            best_val_acc = val_acc
            # classes + backbone travel with the weights so inference can
            # rebuild the exact model without being told what it is.
            torch.save({"model_state": model.state_dict(), "backbone": backbone,
                        "classes": classes, "img_size": img_size},
                       Path(out_dir) / "classifier_best.pt")
            # ASCII only: the default Windows console codepage (cp1252) raises
            # UnicodeEncodeError on non-Latin-1 characters and kills the run.
            print(f"  * new best (val_acc={val_acc:.4f}, val_loss={epoch_stats['val_loss']:.5f})"
                  f" -- checkpoint saved", flush=True)

    with open(Path(out_dir) / "classifier_history.json", "w") as f:
        json.dump(history, f, indent=2)
    if use_mlflow:
        mlflow.end_run()
    print(f"Best val acc: {best_val_acc:.4f}. Saved to {out_dir}/classifier_best.pt")
    return best_val_acc


def load_classifier(checkpoint_path: str, device: str = "cpu"):
    """Load a trained classifier for inference (used by ml/inference.py).

    Returns (model, classes, backbone_name) -- the backbone name comes back
    with the model so callers don't have to re-read the checkpoint from disk
    just to find out which architecture it holds (Grad-CAM needs it to pick a
    target layer, see ml/models/gradcam.default_target_layer).
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to load the classifier.")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(ckpt["backbone"], num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt["classes"], ckpt["backbone"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="dataset root (output of synthetic_generator.py)")
    parser.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet34", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="../checkpoints")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    train(args.data, args.backbone, args.epochs, args.batch_size, args.lr, args.out,
          img_size=args.img_size, num_workers=args.num_workers)
