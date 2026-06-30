import argparse
import csv
from pathlib import Path


def find_default_frames_dir() -> Path:
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "frames_dataset_fresh",
        base_dir / "frames_dataset",
        base_dir / "frames",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return base_dir / "frames_dataset_fresh"


def collect_frame_metadata(frames_dir: Path, output_csv: Path):
    rows = []
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")

    for split_dir in sorted(frames_dir.iterdir()):
        if not split_dir.is_dir():
            continue
        split_name = split_dir.name
        for label_dir in sorted(split_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            label = label_dir.name
            for frame_path in sorted(label_dir.rglob("*.jpg")):
                rows.append({
                    "split": split_name,
                    "label": label,
                    "frame_path": str(frame_path.resolve()),
                })

    if not rows:
        raise ValueError(f"No frame files found under {frames_dir}")

    with output_csv.open("w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["split", "label", "frame_path"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    return rows


def parse_args():
    parser = argparse.ArgumentParser(description="Build CSV metadata for extracted frame datasets.")
    parser.add_argument("--frames-dir", default=str(find_default_frames_dir()), help="Root folder containing extracted frames split by train/val and label.")
    parser.add_argument("--output-csv", default="frames_metadata.csv", help="Path to save the metadata CSV file.")
    return parser.parse_args()


def main():
    args = parse_args()
    frames_dir = Path(args.frames_dir)
    output_csv = Path(args.output_csv)
    rows = collect_frame_metadata(frames_dir, output_csv)
    print(f"✅ Wrote {len(rows)} rows to {output_csv}")
    label_counts = {}
    split_counts = {}
    for row in rows:
        label_counts[row["label"]] = label_counts.get(row["label"], 0) + 1
        split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1
    print("Label counts:")
    for label, count in label_counts.items():
        print(f"  {label}: {count}")
    print("Split counts:")
    for split, count in split_counts.items():
        print(f"  {split}: {count}")


if __name__ == "__main__":
    main()
