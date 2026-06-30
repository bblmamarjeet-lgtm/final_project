import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class FrameCsvDataset(Dataset):
    def __init__(self, csv_path: Path, split: str, transform=None):
        self.csv_path = Path(csv_path)
        self.split = split
        self.transform = transform
        self.samples = []
        self.classes = []
        self.class_to_idx = {}
        self._load_csv()

    def _load_csv(self):
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV metadata file not found: {self.csv_path}")

        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            samples = []
            labels = set()
            for row in reader:
                if row.get("split") != self.split:
                    continue
                image_path = Path(row["frame_path"])
                label = row["label"]
                if image_path.exists():
                    samples.append((image_path, label))
                    labels.add(label)

        if not samples:
            raise ValueError(f"No samples found for split '{self.split}' in {self.csv_path}")

        self.classes = sorted(labels)
        self.class_to_idx = {label: idx for idx, label in enumerate(self.classes)}
        self.samples = [(path, self.class_to_idx[label]) for path, label in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def create_data_loaders(csv_path: Path, img_size: int, batch_size: int, num_workers: int):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dataset = FrameCsvDataset(csv_path, split="train", transform=transform)
    val_dataset = FrameCsvDataset(csv_path, split="val", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, train_dataset.classes


def parse_args():
    parser = argparse.ArgumentParser(description="Load a frame dataset from metadata CSV for PyTorch training.")
    parser.add_argument("--csv", default="frames_metadata.csv", help="Path to frames metadata CSV.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for the loaders.")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size.")
    parser.add_argument("--workers", type=int, default=2, help="Number of DataLoader workers.")
    parser.add_argument("--sample", action="store_true", help="Print a sample batch shape and classes.")
    return parser.parse_args()


def main():
    args = parse_args()
    csv_path = Path(args.csv)

    train_loader, val_loader, classes = create_data_loaders(csv_path, args.img_size, args.batch_size, args.workers)

    print(f"✅ Loaded dataset from {csv_path}")
    print(f"Classes: {classes}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    if args.sample:
        batch = next(iter(train_loader))
        images, labels = batch
        print(f"Sample batch images shape: {images.shape}")
        print(f"Sample batch labels shape: {labels.shape}")


if __name__ == "__main__":
    main()
