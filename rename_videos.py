import argparse
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
LABELS = ["normal", "theft"]


def rename_videos(folder: Path, label: str):
    if not folder.exists() or not folder.is_dir():
        print(f"⚠️  Skipping missing folder: {folder}")
        return

    videos = sorted([p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS])
    if not videos:
        print(f"⚠️  No video files found in {folder}")
        return

    print(f"🔁 Renaming {len(videos)} videos in {folder}")
    for index, video_path in enumerate(videos, start=1):
        new_name = f"{label}_{index:03d}{video_path.suffix.lower()}"
        target_path = folder / new_name
        if target_path.exists() and target_path != video_path:
            print(f"   ❌ Skipping existing target: {target_path.name}")
            continue
        video_path.rename(target_path)
        print(f"   {video_path.name} -> {target_path.name}")


def parse_args():
    parser = argparse.ArgumentParser(description="Rename dataset videos for organized theft/normal folders.")
    parser.add_argument("--videos-dir", default="videos", help="Root folder containing normal/ and theft/ subfolders.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root = Path(args.videos_dir)
    for label in LABELS:
        rename_videos(root / label, label)
    print("\n✅ Video renaming complete.")
