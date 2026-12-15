"""Evaluate a saved checkpoint on the CIFAR-10 test set or on your own photos."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from PIL import Image, ImageOps
from torchvision import transforms

from train import CLASSES, HFCIFAR10, make_model


class OwnPhotos(Dataset):
    """Photos stored as <root>/<class name>/<file>, e.g. my_photos/dog/1.jpg."""
    def __init__(self, root, transform):
        self.transform = transform
        self.samples = [
            (path, label)
            for label, name in enumerate(CLASSES)
            for path in sorted(Path(root, name).glob("*"))
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        if not self.samples:
            raise SystemExit(f"No images found. Expected folders in {root} named: {', '.join(CLASSES)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        # Fix phone rotation, then center-crop to a square and shrink to 32x32.
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        image = ImageOps.fit(image, (32, 32), Image.Resampling.LANCZOS)
        return self.transform(image), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="path to best.pt")
    parser.add_argument("--image-dir", help="evaluate your own photos instead of the CIFAR-10 test set")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", help="default: the checkpoint's folder")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = make_model(checkpoint["model_name"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
    ])
    if args.image_dir:
        tag, data = "own_photos", OwnPhotos(args.image_dir, transform)
    else:
        split = load_dataset("uoft-cs/cifar10", cache_dir=args.data_dir)["test"]
        tag, data = "test", HFCIFAR10(split, transform)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=2)

    criterion = nn.CrossEntropyLoss(reduction="sum")
    confusion = torch.zeros(10, 10, dtype=torch.long)  # rows: true, columns: predicted
    loss_sum, predictions = 0.0, []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            loss_sum += criterion(logits, labels.to(device)).item()
            confidence, predicted = logits.softmax(1).max(1)
            for true, pred, conf in zip(labels.tolist(), predicted.tolist(), confidence.tolist()):
                confusion[true, pred] += 1
                predictions.append((true, pred, conf))

    totals = confusion.sum(1)
    results = {
        "checkpoint": args.checkpoint,
        "model": checkpoint["model_name"],
        "epoch": checkpoint.get("epoch"),
        "data": args.image_dir or "CIFAR-10 test set",
        "images": len(data),
        "accuracy": confusion.diag().sum().item() / len(data),
        "loss": loss_sum / len(data),
        "per_class_accuracy": {
            name: confusion[i, i].item() / totals[i].item()
            for i, name in enumerate(CLASSES) if totals[i] > 0
        },
    }

    out = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).parent
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}_results.json").write_text(json.dumps(results, indent=2))

    with (out / f"{tag}_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "true", "predicted", "confidence"])
        for i, (true, pred, conf) in enumerate(predictions):
            name = data.samples[i][0].name if args.image_dir else i
            writer.writerow([name, CLASSES[true], CLASSES[pred], f"{conf:.4f}"])

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{checkpoint['model_name']} - {tag}")
    threshold = confusion.max().item() / 2
    for i in range(10):
        for j in range(10):
            count = confusion[i, j].item()
            ax.text(j, i, count, ha="center", va="center", fontsize=8,
                    color="white" if count > threshold else "black")
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_confusion_matrix.png", dpi=150)

    print(json.dumps(results, indent=2))
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
