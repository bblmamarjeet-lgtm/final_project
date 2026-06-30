import argparse
import os
import re
import shutil
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2

# =========================================================
# CONFIGURATION
# =========================================================

FRAME_SKIP = 10  # Save every 10th frame

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".dav")
TRASH_PREFIXES = (".trashed-", ".")


def configure_opencv_logging() -> None:
    set_log_level = getattr(cv2, "setLogLevel", None)
    if callable(set_log_level):
        for level_name in ("LOG_LEVEL_SILENT", "LOG_LEVEL_ERROR"):
            level = getattr(cv2, level_name, None)
            if level is not None:
                set_log_level(level)
                break


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]", "_", name)


def find_default_input_dir() -> Path:
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "dataset_fresh" / "val",
        base_dir / "dataset" / "val",
        base_dir / "dataset_fresh" / "train",
        base_dir / "dataset" / "train",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return base_dir / "dataset_fresh" / "train"


def find_default_output_dir() -> Path:
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "frames_dataset_fresh" / "val",
        base_dir / "frames_dataset" / "val",
        base_dir / "frames_dataset_fresh" / "train",
        base_dir / "frames_dataset" / "train",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return base_dir / "frames_dataset_fresh" / "train"


def probe_video_readable(video_path: Path, max_probe_frames: int = 20) -> tuple[bool, int]:
    """Return (readable, estimated_frame_count)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return False, 0

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count > 0:
        cap.release()
        return True, frame_count

    read_ok = 0
    for _ in range(max_probe_frames):
        success, frame = cap.read()
        if not success or frame is None:
            break
        read_ok += 1
    cap.release()
    return read_ok > 0, read_ok


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    base = path.stem
    suffix = path.suffix
    parent = path.parent
    counter = 1
    while True:
        candidate = parent / f"{base}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def quarantine_video(video_path: Path, input_folder: Path, quarantine_dir: Path) -> Path:
    if input_folder.is_dir():
        relative_parent = video_path.relative_to(input_folder).parent
        target_dir = quarantine_dir / relative_parent
    else:
        target_dir = quarantine_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    destination = unique_path(target_dir / video_path.name)
    shutil.move(str(video_path), str(destination))
    return destination


def parse_args():
    default_input = find_default_input_dir()
    default_output = find_default_output_dir()
    default_quarantine = Path(__file__).resolve().parent / "bad_videos"

    parser = argparse.ArgumentParser(description="Extract frames from videos.")
    parser.add_argument(
        "--input-folder",
        default=str(default_input),
        help="Video folder or dataset split folder to scan recursively.",
    )
    parser.add_argument(
        "--output-folder",
        default=str(default_output),
        help="Folder where extracted frames will be saved.",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=FRAME_SKIP,
        help="Save every Nth frame.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames per video (0 = no limit).",
    )
    parser.add_argument(
        "--show-preview",
        action="store_true",
        help="Show live preview window while extracting.",
    )
    parser.add_argument(
        "--quarantine-bad",
        action="store_true",
        help="Move unreadable/corrupted videos to quarantine folder.",
    )
    parser.add_argument(
        "--quarantine-dir",
        default=str(default_quarantine),
        help="Folder where bad videos are moved when --quarantine-bad is enabled.",
    )
    return parser.parse_args()


def is_supported_video(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and not path.name.startswith(TRASH_PREFIXES)
    )


def list_video_files(input_folder: Path):
    if not input_folder.exists():
        print("❌ Input folder does not exist")
        print("📂 Folder:", input_folder)
        sys.exit(1)

    if input_folder.is_file():
        return [input_folder] if is_supported_video(input_folder) else []

    return sorted(path for path in input_folder.rglob("*") if is_supported_video(path))


def build_output_dir(video_path: Path, input_folder: Path, output_folder: Path) -> Path:
    if input_folder.is_file():
        return output_folder

    relative_parent = video_path.relative_to(input_folder).parent
    if not relative_parent.parts:
        return output_folder / "unlabeled"
    return output_folder / relative_parent


def main():
    configure_opencv_logging()

    args = parse_args()
    input_folder = Path(args.input_folder).expanduser().resolve()
    output_folder = Path(args.output_folder).expanduser().resolve()
    quarantine_dir = Path(args.quarantine_dir).expanduser().resolve()
    frame_skip = max(1, args.frame_skip)
    max_frames = args.max_frames if args.max_frames > 0 else None

    # =========================================================
    # CREATE OUTPUT FOLDER
    # =========================================================

    output_folder.mkdir(parents=True, exist_ok=True)

    # =========================================================
    # GET VIDEO FILES
    # =========================================================

    video_files = list_video_files(input_folder)

    if not video_files:
        print("❌ No video files found")
        print("📂 Folder:", input_folder)
        sys.exit(1)

    print(f"✅ Total Videos Found: {len(video_files)}")

    # =========================================================
    # GLOBAL FRAME COUNTER
    # =========================================================

    global_frame_count = 0
    skipped_videos = 0
    failed_writes = 0
    quarantined_videos = 0

    # =========================================================
    # PROCESS VIDEOS
    # =========================================================

    for video_path in video_files:

        print("\n" + "=" * 50)
        print(f"🎥 Processing: {video_path.relative_to(input_folder) if input_folder.is_dir() else video_path.name}")
        print("=" * 50)

        readable, _ = probe_video_readable(video_path)
        if not readable:
            print(f"⚠️  Skipping unreadable/corrupted video: {video_path.name}")
            skipped_videos += 1
            if args.quarantine_bad:
                try:
                    moved_to = quarantine_video(video_path, input_folder, quarantine_dir)
                    quarantined_videos += 1
                    print(f"🗂️  Quarantined: {moved_to}")
                except Exception as exc:
                    print(f"⚠️  Failed to quarantine {video_path.name}: {exc}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"⚠️  Could not open video after probe: {video_path.name}")
            skipped_videos += 1
            if args.quarantine_bad:
                try:
                    moved_to = quarantine_video(video_path, input_folder, quarantine_dir)
                    quarantined_videos += 1
                    print(f"🗂️  Quarantined: {moved_to}")
                except Exception as exc:
                    print(f"⚠️  Failed to quarantine {video_path.name}: {exc}")
            continue

        frame_index = 0
        saved_count = 0
        video_output_dir = build_output_dir(video_path, input_folder, output_folder)
        video_output_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = (
            sanitize_filename("_".join(video_path.relative_to(input_folder).with_suffix("").parts))
            if input_folder.is_dir()
            else sanitize_filename(video_path.stem)
        )

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # =================================================
            # SAVE EVERY Nth FRAME
            # =================================================

            if frame_index % frame_skip == 0:

                frame_filename = f"{safe_stem}_frame_{frame_index:06d}.jpg"

                frame_path = video_output_dir / frame_filename

                success = cv2.imwrite(str(frame_path), frame)

                if success:
                    saved_count += 1
                    global_frame_count += 1
                else:
                    failed_writes += 1

                if max_frames is not None and saved_count >= max_frames:
                    break

                # =============================================
                # PREVIEW WINDOW
                # =============================================

                if args.show_preview:
                    preview = cv2.resize(frame, (640, 360))
                    cv2.imshow("Frame Extraction", preview)

            frame_index += 1

            # =================================================
            # PRESS ESC TO STOP
            # =================================================

            if args.show_preview:
                key = cv2.waitKey(1) & 0xFF

                if key == 27:
                    print("\n🛑 Stopped by User")
                    cap.release()
                    cv2.destroyAllWindows()
                    sys.exit(0)

        cap.release()

        if saved_count == 0:
            print(f"⚠️  No readable frames extracted: {video_path.name}")
            if args.quarantine_bad:
                try:
                    moved_to = quarantine_video(video_path, input_folder, quarantine_dir)
                    quarantined_videos += 1
                    print(f"🗂️  Quarantined: {moved_to}")
                except Exception as exc:
                    print(f"⚠️  Failed to quarantine {video_path.name}: {exc}")

        print(f"✅ Frames Saved: {saved_count}")

    # =========================================================
    # CLEANUP
    # =========================================================

    cv2.destroyAllWindows()

    print("\n" + "=" * 50)
    print("✅ EXTRACTION FINISHED")
    print(f"📂 Output Folder: {output_folder}")
    print(f"🖼️ Total Frames Saved: {global_frame_count}")
    print(f"⏭️  Corrupted/Unreadable Videos Skipped: {skipped_videos}")
    print(f"🗂️  Quarantined Videos: {quarantined_videos}")
    if args.quarantine_bad:
        print(f"📦 Quarantine Folder: {quarantine_dir}")
    print(f"⚠️  Failed Frame Writes: {failed_writes}")
    print("=" * 50)


if __name__ == "__main__":
    main()