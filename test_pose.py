import argparse
import datetime
import math
import os
import sys
import threading
from contextlib import contextmanager, nullcontext
from collections import defaultdict, deque
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
from ultralytics import YOLO

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".dav")
SAVE_DIR = Path("clips")
SCREENSHOTS_DIR = Path("clips/screenshots")
PRE_FRAMES = 50
POST_FRAMES = 100


def configure_opencv_logging() -> None:
    set_log_level = getattr(cv2, "setLogLevel", None)
    if callable(set_log_level):
        for level_name in ("LOG_LEVEL_SILENT", "LOG_LEVEL_ERROR"):
            level = getattr(cv2, level_name, None)
            if level is not None:
                set_log_level(level)
                break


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


def decoder_stderr_context(enabled: bool):
    return suppress_stderr() if enabled else nullcontext()


def play_alarm(sound_file=None, beep_hz=1000, beep_ms=400, repeats=3):
    """Play alarm in caller's thread — call from a daemon thread to avoid blocking."""
    try:
        import winsound  # Windows built-in
        if sound_file and Path(sound_file).exists():
            for _ in range(repeats):
                winsound.PlaySound(str(sound_file), winsound.SND_FILENAME)
        else:
            for _ in range(repeats):
                winsound.Beep(beep_hz, beep_ms)
    except Exception as e:
        # Fallback: print BEL character to terminal
        print(f"\a\a\a⚠️  Alarm sound failed ({e}); using terminal bell.")


def trigger_alarm_async(sound_file=None):
    """Fire-and-forget alarm in a daemon thread so video processing is not blocked."""
    t = threading.Thread(target=play_alarm, args=(sound_file,), daemon=True)
    t.start()


def _ps_single_quote(text):
    """Escape text for use inside a PowerShell single-quoted string literal."""
    return str(text).replace("'", "''")


def save_screenshot(frame, video_stem, track_id, timestamp):
    """Save a full-resolution JPEG screenshot for the theft event."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = SCREENSHOTS_DIR / f"theft_{video_stem}_{track_id}_{timestamp}.jpg"
    cv2.imwrite(str(filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return filename


def send_windows_notification(title, message):
    """Send a Windows balloon/toast notification via PowerShell (no extra packages needed)."""
    safe_title = _ps_single_quote(title)
    safe_message = _ps_single_quote(message)
    ps_script = f"""
Add-Type -AssemblyName System.Windows.Forms
$notify = New-Object System.Windows.Forms.NotifyIcon
$notify.Icon = [System.Drawing.SystemIcons]::Warning
$notify.Visible = $true
$notify.ShowBalloonTip(8000, '{safe_title}', '{safe_message}', [System.Windows.Forms.ToolTipIcon]::Warning)
Start-Sleep -Seconds 9
$notify.Dispose()
"""
    try:
        import subprocess
        subprocess.Popen(
            ["powershell", "-WindowStyle", "Hidden", "-NonInteractive", "-Command", ps_script],
            creationflags=0x08000000,  # CREATE_NO_WINDOW — silent background process
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"⚠️  Windows notification failed: {e}")


def trigger_security_alert_async(title="🚨 Security Alert!", message="Potential theft detected.\nPlease investigate immediately."):
    """Send the Windows desktop notification in a daemon thread."""
    t = threading.Thread(target=send_windows_notification, args=(title, message), daemon=True)
    t.start()


def _speak_text(text):
    """Speak text using Windows built-in SpeechSynthesizer via PowerShell."""
    safe_text = _ps_single_quote(text)
    ps_script = (
        f"Add-Type -AssemblyName System.Speech; "
        f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Rate = -1; "
        f"$s.Volume = 100; "
        f"$s.Speak('{safe_text}')"
    )
    try:
        import subprocess
        proc = subprocess.Popen(
            ["powershell", "-WindowStyle", "Hidden", "-NonInteractive", "-Command", ps_script],
            creationflags=0x08000000,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        proc.wait()  # block this thread (not the main thread) until speech finishes
    except Exception as e:
        print(f"⚠️  TTS failed: {e}")


def speak_alert_async(
    message="Security Alert! Potential theft detected. Please investigate immediately.",
):
    """Speak the alert message in a daemon thread so video is not blocked."""
    t = threading.Thread(target=_speak_text, args=(message,), daemon=True)
    t.start()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run pose-based theft detection on a folder of videos."
    )
    parser.add_argument(
        "--source",
        default="videos",
        help="Video folder or single video file to process.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n-pose.pt",
        help="Path to the YOLO pose model.",
    )
    parser.add_argument(
        "--tracker",
        default="bytetrack.yaml",
        help="Ultralytics tracker config (use bytetrack.yaml to avoid GMC optical-flow warnings).",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Pose confidence threshold.")
    parser.add_argument(
        "--hide-distance",
        type=float,
        default=60,
        help="Distance from hip to wrist that indicates a hide/pick motion.",
    )
    parser.add_argument(
        "--pick-frames",
        type=int,
        default=3,
        help="Number of frames a hand must be away to mark pick state.",
    )
    parser.add_argument(
        "--return-frames",
        type=int,
        default=2,
        help="Number of frames a hand must return to mark suspicious state.",
    )
    parser.add_argument(
        "--alarm-sound",
        default=None,
        help="Path to a .wav alarm sound file. If omitted, system beeps are used.",
    )
    parser.add_argument(
        "--no-alarm",
        action="store_true",
        help="Disable the audible alarm entirely.",
    )
    parser.add_argument(
        "--silence-native-decoder-logs",
        action="store_true",
        help="Silence native FFmpeg/OpenCV stderr decoder logs during frame decode.",
    )
    return parser.parse_args()


def distance(point1, point2):
    return math.hypot(float(point1[0]) - float(point2[0]), float(point1[1]) - float(point2[1]))


def list_videos(source_path):
    source = Path(source_path)
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(
            [p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
        )
    raise ValueError(f"Source path not found: {source}")


def update_person(person, hand_distance, hide_distance, pick_frames, return_frames):
    if hand_distance > hide_distance:
        person["pick_count"] += 1
        person["return_count"] = 0
        person["stability"] = 0
    else:
        person["return_count"] += 1
        person["stability"] += 1

    if person["state"] == "normal" and person["pick_count"] >= pick_frames:
        person["state"] = "picked"

    if person["state"] == "picked" and person["return_count"] >= return_frames:
        person["state"] = "suspicious"
        person["suspicion"] += 1
        person["pick_count"] = 0
        person["return_count"] = 0
        person["stability"] = 0

    if person["state"] == "suspicious" and person["stability"] >= return_frames:
        person["state"] = "normal"
        person["pick_count"] = 0
        person["return_count"] = 0
        person["stability"] = 0

    return person["state"] == "suspicious"


def draw_person_box(frame, box, track_id, hip_center, state, suspicion):
    x1, y1, x2, y2 = box
    if state == "suspicious":
        color = (0, 0, 255)
    elif state == "picked":
        color = (0, 255, 255)
    else:
        color = (0, 255, 0)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.circle(frame, (int(hip_center[0]), int(hip_center[1])), 5, (255, 0, 0), -1)
    cv2.putText(
        frame,
        f"ID:{track_id} {state} S:{suspicion}",
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )


def process_video(
    video_path, model, conf, hide_distance, pick_frames, return_frames, tracker,
    alarm_sound=None, no_alarm=False, silence_native_decoder_logs=False,
):
    with decoder_stderr_context(silence_native_decoder_logs):
        cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"🎥 Processing: {video_path.name} | {width}x{height} @ {fps:.2f} fps")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    buffer = deque(maxlen=PRE_FRAMES)
    writers = {}
    recording = defaultdict(bool)
    post_count = defaultdict(int)
    alerted = set()          # track IDs that have already triggered screenshot + alarm
    expected_size = None
    warned_size_fix = False

    persons = defaultdict(lambda: {
        "pick_count": 0,
        "return_count": 0,
        "stability": 0,
        "state": "normal",
        "suspicion": 0,
    })

    while True:
        with decoder_stderr_context(silence_native_decoder_logs):
            ret, frame = cap.read()
        if not ret:
            print(f"✅ Finished: {video_path.name}")
            break

        if expected_size is None:
            expected_size = (frame.shape[1], frame.shape[0])
            width, height = expected_size
        elif (frame.shape[1], frame.shape[0]) != expected_size:
            frame = cv2.resize(frame, expected_size)
            if not warned_size_fix:
                print(
                    f"⚠️  Frame size changed in {video_path.name}; "
                    f"normalizing to {expected_size[0]}x{expected_size[1]} for stable tracking."
                )
                warned_size_fix = True

        results = model.track(frame, persist=True, conf=conf, verbose=False, tracker=tracker)
        display = frame.copy()
        theft_alert = False

        if (
            results
            and results[0].boxes is not None
            and results[0].keypoints is not None
            and results[0].boxes.id is not None
        ):
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            ids = results[0].boxes.id.int().cpu().tolist()
            keypoints = results[0].keypoints.xy.cpu().numpy()

            for box, track_id, person_kpts in zip(boxes, ids, keypoints):
                if len(person_kpts) < 17:
                    continue

                left_wrist = person_kpts[9]
                right_wrist = person_kpts[10]
                left_hip = person_kpts[11]
                right_hip = person_kpts[12]

                if left_hip[0] <= 0 and right_hip[0] <= 0:
                    continue

                hip_center = (
                    (left_hip[0] + right_hip[0]) / 2,
                    (left_hip[1] + right_hip[1]) / 2,
                )
                hand_distance = max(
                    distance(left_wrist, hip_center),
                    distance(right_wrist, hip_center),
                )

                is_suspicious = update_person(
                    persons[track_id],
                    hand_distance,
                    hide_distance,
                    pick_frames,
                    return_frames,
                )
                if is_suspicious:
                    theft_alert = True

                    # First-time alert for this track_id: screenshot + alarm + clip
                    if track_id not in alerted:
                        alerted.add(track_id)
                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

                        # 1. Screenshot
                        shot_path = save_screenshot(
                            display, video_path.stem, track_id, timestamp
                        )
                        print(f"📸 Screenshot saved: {shot_path}")

                        # 2. Alarm
                        if not no_alarm:
                            trigger_alarm_async(alarm_sound)
                            print("🔔 Alarm triggered!")

                        # 3. Windows desktop notification
                        trigger_security_alert_async(
                            title="🚨 Security Alert!",
                            message=(
                                "Potential theft detected.\n"
                                "Please investigate immediately."
                            ),
                        )
                        print("🖥️  Desktop notification sent.")

                        # 4. Voice announcement
                        speak_alert_async(
                            "Security Alert! Potential theft detected. "
                            "Please investigate immediately."
                        )
                        print("🔊 Voice alert speaking...")

                    if not recording[track_id]:
                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        clip_path = SAVE_DIR / f"suspicious_{video_path.stem}_{track_id}_{timestamp}.mp4"
                        writer = cv2.VideoWriter(
                            str(clip_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            max(int(fps), 10),
                            (width, height),
                        )
                        for buffered_frame in buffer:
                            writer.write(buffered_frame)
                        writers[track_id] = writer
                        recording[track_id] = True
                        post_count[track_id] = 0
                        print(f"🚨 Clip started: {clip_path}")

                draw_person_box(
                    display,
                    box,
                    track_id,
                    hip_center,
                    persons[track_id]["state"],
                    persons[track_id]["suspicion"],
                )

        if theft_alert:
            cv2.putText(
                display,
                "POSSIBLE THEFT DETECTED",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
            )

        for track_id, writer in list(writers.items()):
            if recording[track_id]:
                writer.write(display)
                post_count[track_id] += 1
                if post_count[track_id] > POST_FRAMES:
                    writer.release()
                    recording[track_id] = False
                    print(f"✅ Saved suspicious clip for ID {track_id}")

        buffer.append(display.copy())
        cv2.imshow("Theft Pose Tracker", display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            cap.release()
            for writer in writers.values():
                if writer is not None:
                    writer.release()
            cv2.destroyAllWindows()
            sys.exit(0)
        if key == ord("n"):
            print(f"⏭ Skipping video: {video_path.name}")
            break

    cap.release()
    for writer in writers.values():
        if writer is not None:
            writer.release()


def main():
    configure_opencv_logging()
    args = parse_args()
    try:
        video_paths = list_videos(args.source)
    except ValueError as exc:
        print(f"❌ {exc}")
        sys.exit(1)

    if not video_paths:
        print("❌ No video files found in source.")
        sys.exit(1)

    print(f"✅ Found {len(video_paths)} video(s) in {args.source}")
    model = YOLO(args.model)

    for path in video_paths:
        process_video(
            path,
            model,
            args.conf,
            args.hide_distance,
            args.pick_frames,
            args.return_frames,
            args.tracker,
            alarm_sound=args.alarm_sound,
            no_alarm=args.no_alarm,
            silence_native_decoder_logs=args.silence_native_decoder_logs,
        )

    cv2.destroyAllWindows()
    print("\n✅ All videos processed.")


if __name__ == "__main__":
    main()
