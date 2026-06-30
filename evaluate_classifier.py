import argparse
from pathlib import Path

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


def create_loaders(data_dir: Path, csv_path: Path | None, img_size: int, batch_size: int, num_workers: int):
    if csv_path:
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV metadata file not found: {csv_path}")

        transform = make_transform(img_size)
        train_dataset = FrameCsvDataset(csv_path, split="train", transform=transform)
        val_dataset = FrameCsvDataset(csv_path, split="val", transform=transform)
        classes = train_dataset.classes
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return None, val_loader, classes

    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    transform = make_transform(img_size)
    val_dataset = datasets.ImageFolder(data_dir / "val", transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return None, val_loader, val_dataset.classes


def evaluate(model, loader, device):
    model.eval()
    running_corrects = 0
    total = 0
    predictions = []
    labels = []

    with torch.no_grad():
        for inputs, target in loader:
            inputs = inputs.to(device)
            target = target.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == target).item()
            total += target.size(0)
            predictions.extend(preds.cpu().tolist())
            labels.extend(target.cpu().tolist())

    accuracy = running_corrects / total if total else 0.0
    return accuracy, total, predictions, labels


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained theft/normal classifier.")
    parser.add_argument("--model-path", default="theft_classifier.pth", help="Path to the trained model weights.")
    parser.add_argument("--data-dir", default=str(find_default_data_dir()), help="Dataset folder containing val/ subfolder.")
    parser.add_argument("--csv", default=None, help="Optional frames metadata CSV to load validation split.")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size.")
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")
    parser.add_argument("--workers", type=int, default=2, help="Number of DataLoader workers.")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA even if available.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    _, val_loader, classes = create_loaders(Path(args.data_dir), Path(args.csv) if args.csv else None, args.img_size, args.batch_size, args.workers)

    if not classes:
        raise SystemExit("No classes found for evaluation.")

    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    model.load_state_dict(torch.load(model_path, map_location=device))

    accuracy, total, predictions, labels = evaluate(model, val_loader, device)
    print(f"✅ Evaluation complete")
    print(f"  Model: {model_path}")
    print(f"  Validation samples: {total}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Classes: {classes}")

    counts = {label: 0 for label in classes}
    for label in labels:
        counts[classes[label]] += 1
    print("  Label counts:")
    for label, count in counts.items():
        print(f"    {label}: {count}")


if __name__ == "__main__":
    main()
