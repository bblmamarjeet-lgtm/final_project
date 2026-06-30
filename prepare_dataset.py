import argparse
import random
import shutil
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".dav"}
TRASH_PREFIXES = (".trashed-", ".")
LABELS = ["normal", "theft"]


def is_supported_video(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and not path.name.startswith(TRASH_PREFIXES)
    )


def find_videos(source_dir: Path, label: str):
    label_dir = source_dir / label
    if not label_dir.exists() or not label_dir.is_dir():
        return []
    return [p for p in sorted(label_dir.iterdir()) if is_supported_video(p)]


def copy_split_videos(source_files, target_dir: Path, copy_files: bool):
    target_dir.mkdir(parents=True, exist_ok=True)
    for source in source_files:
        dest = target_dir / source.name
        if dest.exists():
            continue
        if copy_files:
            shutil.copy2(source, dest)
        else:
            shutil.move(source, dest)


def main():
    parser = argparse.ArgumentParser(description="Prepare organized theft/normal dataset folders.")
    parser.add_argument("--videos-dir", default="videos", help="Input folder with normal/ and theft/ subfolders.")
    parser.add_argument("--dataset-dir", default="dataset_fresh", help="Output dataset folder.")
    parser.add_argument("--split-ratio", type=float, default=0.8, help="Train split ratio (rest goes to val).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val split.")
    parser.add_argument("--move", action="store_true", help="Move files instead of copying them.")
    args = parser.parse_args()

    random.seed(args.seed)
    root = Path(args.videos_dir)
    output_root = Path(args.dataset_dir)

    if not root.exists():
        raise SystemExit(f"Input videos folder not found: {root}")

    for label in LABELS:
        source_files = find_videos(root, label)
        if not source_files:
            print(f"⚠️  No videos found for label: {label} in {root / label}")
            continue

        random.shuffle(source_files)
        split_index = int(len(source_files) * args.split_ratio)
        train_files = source_files[:split_index] if len(source_files) > 1 else source_files
        val_files = source_files[split_index:] if len(source_files) > 1 else []

        train_dir = output_root / "train" / label
        val_dir = output_root / "val" / label
        copy_split_videos(train_files, train_dir, copy_files=not args.move)
        copy_split_videos(val_files, val_dir, copy_files=not args.move)

        print(f"✅ {label}: {len(train_files)} train, {len(val_files)} val")

    for split in ["train", "val"]:
        for label in LABELS:
            (output_root / split / label).mkdir(parents=True, exist_ok=True)

    print("\nDataset structure ready:")
    print(f"  {output_root}/train/normal")
    print(f"  {output_root}/train/theft")
    print(f"  {output_root}/val/normal")
    print(f"  {output_root}/val/theft")


if __name__ == "__main__":
    main()
