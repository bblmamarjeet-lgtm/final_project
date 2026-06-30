import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

from csv_dataset_loader import FrameCsvDataset


def find_default_data_dir() -> Path:
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "frames_dataset_fresh",
        base_dir / "frames_dataset",
        base_dir / "dataset_fresh",
        base_dir / "dataset",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return base_dir / "dataset"


def make_transform(img_size: int):
    return transforms.Compose([

        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def create_val_loader(data_dir: Path, csv_path: Path | None, img_size: int, batch_size: int, num_workers: int):
    transform = make_transform(img_size)
    if csv_path:
        if not csv_path.exists():
            raise SystemExit(
                f"❌ CSV metadata file not found: {csv_path}\n"
                f"To generate it, run:\n"
                f"  1. python extract_frames.py --dataset-dir dataset_fresh --output-dir frames_dataset_fresh\n"
                f"  2. python build_frame_metadata.py --frames-dir frames_dataset_fresh --output-csv frames_metadata.csv"
            )
        val_dataset = FrameCsvDataset(csv_path, split="val", transform=transform)
        if len(val_dataset) == 0:
            raise SystemExit(
                f"❌ No validation samples found in CSV: {csv_path}\n"
                f"Ensure frames are extracted and metadata is built correctly."
            )
        classes = val_dataset.classes
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return val_loader, classes

    val_dir = data_dir / "val"
    if not val_dir.exists():
        raise SystemExit(
            f"❌ Validation directory not found: {val_dir}\n"
            f"To prepare the dataset, run:\n"
            f"  1. Put videos in videos/normal/ and videos/theft/\n"
            f"  2. python rename_videos.py --videos-dir videos\n"
            f"  3. python prepare_dataset.py --videos-dir videos --dataset-dir dataset_fresh\n"
            f"  4. python extract_frames.py --dataset-dir dataset_fresh --output-dir frames_dataset_fresh\n"
        )

    val_dataset = datasets.ImageFolder(val_dir, transform=transform)
    if len(val_dataset) == 0:
        raise SystemExit(
            f"❌ No images found in validation directory: {val_dir}\n"
            f"Expected structure: {val_dir}/normal/*.jpg and {val_dir}/theft/*.jpg\n"
            f"To extract frames, run:\n"
            f"  python extract_frames.py --dataset-dir dataset_fresh --output-dir frames_dataset_fresh"
        )
    classes = val_dataset.classes
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return val_loader, classes


def load_model(model_path: Path, num_classes: int, device: torch.device):
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def evaluate(model, loader, device):
    preds = []
    targets = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            preds.extend(predicted.cpu().tolist())
            targets.extend(labels.cpu().tolist())

    return np.array(preds), np.array(targets)


def plot_confusion_matrix(cm, classes, output_path: Path):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def compute_metrics(preds, targets, classes):
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1

    accuracy = np.mean(preds == targets)
    support = cm.sum(axis=1).astype(float)
    precision = np.zeros(len(classes), dtype=float)
    recall = np.zeros(len(classes), dtype=float)
    f1 = np.zeros(len(classes), dtype=float)
    for i in range(len(classes)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision[i] = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall[i] = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1[i] = 2 * precision[i] * recall[i] / (precision[i] + recall[i]) if precision[i] + recall[i] > 0 else 0.0

    return accuracy, cm, precision, recall, f1, support


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a classifier evaluation report and confusion matrix plot.")
    parser.add_argument("--model-path", default="theft_classifier.pth", help="Path to trained model weights.")
    parser.add_argument("--data-dir", default=str(find_default_data_dir()), help="Dataset folder containing val/ subfolder.")
    parser.add_argument("--csv", default=None, help="Optional frames metadata CSV to load validation split.")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for evaluation.")
    parser.add_argument("--workers", type=int, default=2, help="Number of DataLoader workers.")
    parser.add_argument("--output", default="evaluation_report.png", help="Output path for the confusion matrix plot.")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA even if available.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    csv_path = Path(args.csv) if args.csv else None
    val_loader, classes = create_val_loader(Path(args.data_dir), csv_path, args.img_size, args.batch_size, args.workers)

    if not classes:
        raise SystemExit("No classes found for evaluation.")

    model = load_model(Path(args.model_path), len(classes), device)
    preds, targets = evaluate(model, val_loader, device)
    accuracy, cm, precision, recall, f1, support = compute_metrics(preds, targets, classes)

    output_path = Path(args.output)
    plot_confusion_matrix(cm, classes, output_path)

    print("✅ Evaluation report generated")
    print(f"  Model: {args.model_path}")
    print(f"  Output plot: {output_path}")
    print(f"  Accuracy: {accuracy:.4f}")
    print("Class metrics:")
    for i, label in enumerate(classes):
        print(f"  {label}: support={int(support[i])}, precision={precision[i]:.4f}, recall={recall[i]:.4f}, f1={f1[i]:.4f}")


if __name__ == "__main__":
    main()
