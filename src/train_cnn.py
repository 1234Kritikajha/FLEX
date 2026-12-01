"""Train an exercise image classifier from dataset/train and dataset/val."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:
    from .cnn_model import build_model
except ImportError:
    from cnn_model import build_model

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise SystemExit(
            "Dataset folders missing. Create dataset/train/<class>/ and "
            "dataset/val/<class>/, then place labeled images inside them. "
            "See DATASET_GUIDE.md."
        )

    train_tfms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tfms)
    val_ds = datasets.ImageFolder(str(val_dir), transform=val_tfms)

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("Train and validation folders must both contain images.")
    if train_ds.class_to_idx != val_ds.class_to_idx:
        raise SystemExit(
            "Train/val class folders differ. Both must contain the same class names."
        )
    if len(train_ds.classes) < 2:
        raise SystemExit("At least two exercise classes are required.")

    device = get_device()
    print(f"Device: {device}")
    print(f"Classes: {train_ds.classes}")
    print(f"Images: train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )

    model = build_model(len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        metrics = {}

        for phase, loader in (("train", train_loader), ("val", val_loader)):
            is_train = phase == "train"
            model.train(is_train)
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)
                if is_train:
                    optimizer.zero_grad(set_to_none=True)

                with torch.set_grad_enabled(is_train):
                    logits = model(images)
                    loss = criterion(logits, labels)
                    if is_train:
                        loss.backward()
                        optimizer.step()

                batch = labels.size(0)
                running_loss += loss.item() * batch
                running_correct += (logits.argmax(1) == labels).sum().item()
                running_total += batch

            metrics[f"{phase}_loss"] = running_loss / max(running_total, 1)
            metrics[f"{phase}_acc"] = running_correct / max(running_total, 1)

        scheduler.step(metrics["val_loss"])
        elapsed = time.time() - epoch_start
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={metrics['train_loss']:.4f} "
            f"train_acc={metrics['train_acc']:.3%} | "
            f"val_loss={metrics['val_loss']:.4f} "
            f"val_acc={metrics['val_acc']:.3%} | {elapsed:.1f}s"
        )

        if metrics["val_acc"] > best_val_acc:
            best_val_acc = metrics["val_acc"]
            best_state = copy.deepcopy(model.state_dict())
            checkpoint = {
                "architecture": "ExerciseCNN",
                "model_state_dict": best_state,
                "classes": train_ds.classes,
                "class_to_idx": train_ds.class_to_idx,
                "image_size": IMAGE_SIZE,
                "mean": MEAN,
                "std": STD,
                "best_val_accuracy": best_val_acc,
                "epoch": epoch,
            }
            torch.save(checkpoint, MODEL_DIR / "exercise_cnn.pth")

    final_checkpoint = {
        "architecture": "ExerciseCNN",
        "model_state_dict": model.state_dict(),
        "classes": train_ds.classes,
        "class_to_idx": train_ds.class_to_idx,
        "image_size": IMAGE_SIZE,
        "mean": MEAN,
        "std": STD,
        "best_val_accuracy": best_val_acc,
        "final_epoch": args.epochs,
    }
    torch.save(final_checkpoint, MODEL_DIR / "exercise_cnn_final.pth")

    # Ensure the primary inference checkpoint contains the best validation weights.
    best_checkpoint = torch.load(
        MODEL_DIR / "exercise_cnn.pth", map_location="cpu", weights_only=False
    )
    model.load_state_dict(best_checkpoint["model_state_dict"])
    print(f"Best validation accuracy: {best_val_acc:.3%}")
    print(f"Best checkpoint: {MODEL_DIR / 'exercise_cnn.pth'}")
    print(f"Final checkpoint: {MODEL_DIR / 'exercise_cnn_final.pth'}")


if __name__ == "__main__":
    seed_everything()
    main()
