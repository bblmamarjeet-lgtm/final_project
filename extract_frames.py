import argparse
from contextlib import contextmanager
import os
import re
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".dav"}
TRASH_PREFIXES = (".trashed-", ".")


@contextmanager
def suppress_stderr():
    """Temporarily redirect process stderr to os.devnull to hide native decoder spam."""
    old_stderr_fd = os.dup(2)
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        os.dup2(old_stderr_fd, 2)
        os.close(old_stderr_fd)


def configure_opencv_logging() -> None:
    set_log_level = getattr(cv2, "setLogLevel", None)
    if callable(set_log_level):
        for level_name in ("LOG_LEVEL_SILENT", "LOG_LEVEL_ERROR"):
            level = getattr(cv2, level_name, None)
            if level is not None:
                set_log_level(level)
                break


def find_default_dataset_dir() -> Path:
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "dataset_fresh",
        base_dir / "dataset",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return base_dir / "dataset_fresh"


def find_default_output_dir() -> Path:
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "frames_dataset_fresh",
        base_dir / "frames_dataset",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return base_dir / "frames_dataset_fresh"


def safe_path(path: Path | str) -> str:
    return str(path).encode("ascii", errors="backslashreplace").decode("ascii")


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]", "_", name)


def is_supported_video(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and not path.name.startswith(TRASH_PREFIXES)
    )


def find_video_files(folder: Path):
    return sorted([p for p in folder.iterdir() if is_supported_video(p)])


def probe_video_readable(video_path: Path, max_probe_frames: int = 20) -> bool:
    with suppress_stderr():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return False

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count > 0:
            cap.release()
            return True

        readable_frames = 0
        for _ in range(max_probe_frames):
            success, frame = cap.read()
            if not success or frame is None:
                break
            readable_frames += 1

        cap.release()
        return readable_frames > 0


def extract_frames_from_video(video_path: Path, output_folder: Path, frame_skip: int, max_frames: int | None):
    output_folder.mkdir(parents=True, exist_ok=True)

    if not probe_video_readable(video_path):
        return 0, "unreadable"

    with suppress_stderr():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return 0, "unreadable"

        saved = 0
        frame_index = 0
        while True:
            success, frame = cap.read()
            if not success:
                break

            if frame_index % frame_skip == 0:
                frame_name = f"{sanitize_filename(video_path.stem)}_{frame_index:06d}.jpg"
                frame_path = output_folder / frame_name
                try:
                    cv2.imwrite(str(frame_path), frame)
                except Exception as exc:
                    print(f"ERROR: Failed to write frame {frame_path}: {exc}")
                    break
                saved += 1
                if max_frames and saved >= max_frames:
                    break

            frame_index += 1

        cap.release()

    if saved == 0:
        return 0, "no_frames"
    return saved, "ok"


def extract_frames(dataset_dir: Path, output_dir: Path, frame_skip: int, max_frames: int | None):
    splits = [d.name for d in dataset_dir.iterdir() if d.is_dir() and d.name in {"train", "val"}]
    if not splits:
        splits = ["."]

    total_saved = 0
    unreadable_videos = 0
    zero_frame_videos = 0
    for split in splits:
        current_dir = dataset_dir / split if split != "." else dataset_dir
        for label_dir in sorted([d for d in current_dir.iterdir() if d.is_dir()]):
            label = label_dir.name
            videos = find_video_files(label_dir)
            if not videos:
                print(f"WARNING: No videos found in {safe_path(label_dir)}")
                continue

            target_dir = output_dir / split / label if split != "." else output_dir / label
            for video_path in videos:
                saved, status = extract_frames_from_video(video_path, target_dir, frame_skip, max_frames)
                if saved:
                    print(f"Saved {saved} frame(s) from {safe_path(video_path.name)} to {safe_path(target_dir)}")
                elif status == "unreadable":
                    unreadable_videos += 1
                    print(f"WARNING: Skipping unreadable/corrupted video: {safe_path(video_path)}")
                elif status == "no_frames":
                    zero_frame_videos += 1
                    print(f"WARNING: Video readable but no frames extracted: {safe_path(video_path)}")
                total_saved += saved

    print(f"\nTotal frames saved: {total_saved}")
    print(f"Unreadable/corrupted videos skipped: {unreadable_videos}")
    print(f"Readable videos with 0 extracted frames: {zero_frame_videos}")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract frames from theft and normal dataset videos.")
    parser.add_argument("--dataset-dir", default=str(find_default_dataset_dir()), help="Dataset folder containing train/ and val/ subfolders.")
    parser.add_argument("--output-dir", default=str(find_default_output_dir()), help="Output folder for extracted frames.")
    parser.add_argument("--frame-skip", type=int, default=10, help="Save every Nth frame from each video.")
    parser.add_argument("--max-frames", type=int, default=0, help="Maximum frames per video (0 = no limit).")
    return parser.parse_args()


def main():
    configure_opencv_logging()

    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.exists():
        raise SystemExit(
            f"❌ Dataset folder not found: {dataset_dir}\n"
            f"\nTo prepare the dataset, run:\n"
            f"  1. Put videos in videos/normal/ and videos/theft/\n"
            f"  2. python rename_videos.py --videos-dir videos\n"
            f"  3. python prepare_dataset.py --videos-dir videos --dataset-dir dataset_fresh\n"
            f"  4. python extract_frames.py --dataset-dir dataset_fresh --output-dir frames_dataset_fresh"
        )

    output_dir = Path(args.output_dir)
    #
    max_frames = args.max_frames if args.max_frames > 0 else None
    
    # Check if dataset has any content
    has_content = False
    for item in dataset_dir.iterdir():
        if item.is_dir():
            has_content = True
            break
    
    if not has_content:
        raise SystemExit(
            f"❌ Dataset directory is empty: {dataset_dir}\n"
            f"\nExpected structure:\n"
            f"  dataset/train/normal/*.mp4\n"
            f"  dataset/train/theft/*.mp4\n"
            f"  dataset/val/normal/*.mp4\n"
            f"  dataset/val/theft/*.mp4\n"
            f"\nTo prepare the dataset, run:\n"
            f"  python prepare_dataset.py --videos-dir videos --dataset-dir dataset_fresh"
        )
    
    extract_frames(dataset_dir, output_dir, args.frame_skip, max_frames)


if __name__ == "__main__":
    main()
