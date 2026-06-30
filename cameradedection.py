import argparse
import datetime
import math
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms, models
from ultralytics import YOLO

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
PRE_FRAMES = 50
POST_FRAMES = 100


def parse_args():
    parser = argparse.ArgumentParser(description="Run theft detection on saved videos.")
    parser.add_argument("--video-source", default=r"C:\Test Video", help="Folder or file path for video input.")
    parser.add_argument("--model", default="yolov8n-pose.pt", help="YOLO pose model path.")
    parser.add_argument("--classifier-model", default=None, help="Optional trained classifier model (.pth file) for secondary verification.")
    parser.add_argument("--labels-file", default=None, help="Optional labels file for classifier class order.")
    parser.add_argument("--conf", type=float, default=0.35, help="Pose confidence threshold.")
    parser.add_argument("--cls-conf", type=float, default=0.5, help="Classifier confidence threshold.")
    parser.add_argument("--hide-distance", type=float, default=60.0, help="Distance threshold for hiding motion.")
    parser.add_argument("--pick-frames", type=int, default=3, help="Frames required to mark pick state.")
    parser.add_argument("--theft-frames", type=int, default=2, help="Frames required to confirm theft state.")
    parser.add_argument("--save-dir", default="clips/live", help="Directory to save theft clips and screenshots.")
    parser.add_argument("--save-clips", action="store_true", help="Save a short theft video clip when theft is detected.")
    parser.add_argument("--save-screenshots", action="store_true", help="Save a screenshot when theft is detected.")
    parser.add_argument("--show", action="store_true", help="Show video output in a window.")
    parser.add_argument("--camera-index", type=int, default=None, help="Use webcam camera index instead of saved videos.")
    return parser.parse_args()


def list_videos(source_path):
    source = Path(source_path)
    if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
        return [source]
    if source.is_dir():
        return sorted([p for p in source.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS])
    raise ValueError(f"Source path not found or not a valid video path: {source}")


def distance(p1, p2):
    return math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1]))


def update_person(person, hand_distance, hide_distance, pick_frames, theft_frames):
    if hand_distance > hide_distance:
        person["pick_count"] += 1
        person["return_count"] = 0
        person["stability"] = 0
    else:
        person["return_count"] += 1
        person["stability"] += 1

    if person["state"] == "normal" and person["pick_count"] >= pick_frames:
        person["state"] = "picked"
    elif person["state"] == "picked" and person["return_count"] >= theft_frames:
        person["state"] = "theft"
        person["theft_count"] += 1
        person["pick_count"] = 0
        person["return_count"] = 0
        person["stability"] = 0
    elif person["state"] == "theft" and person["stability"] >= theft_frames:
        person["state"] = "normal"
        person["pick_count"] = 0
        person["return_count"] = 0
        person["stability"] = 0

    return person["state"] == "theft"


def draw_person(frame, box, track_id, hip_center, state, theft_count):
    x1, y1, x2, y2 = box
    if state == "theft":
        color = (0, 0, 255)
    elif state == "picked":
        color = (0, 255, 255)
    else:
        color = (0, 255, 0)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.circle(frame, (int(hip_center[0]), int(hip_center[1])), 5, (255, 0, 0), -1)
    cv2.putText(frame, f"ID:{track_id} {state} T:{theft_count}", (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def create_writer(path, fps, width, height):
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), max(int(fps) or 20, 10), (width, height))


def load_classifier(model_path, device):
    """Load trained classifier model. Returns (model, transform) or (None, None) if load fails."""
    if not model_path or not Path(model_path).exists():
        return None, None
    try:
        model = models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)  # 2 classes: normal, theft
        model = model.to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        return model, transform
    except Exception as exc:
        print(f"⚠️ Failed to load classifier: {exc}")
        return None, None


def load_labels(labels_path):
    if not labels_path:
        return None
    p = Path(labels_path)
    if not p.exists():
        return None
    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {i: name for i, name in enumerate(lines)}


def classify_crop(model, transform, crop, device, labels=None):
    """Classify a crop (OpenCV BGR) using the classifier. Returns (label, confidence)."""
    if model is None or transform is None:
        return "unknown", 0.0
    try:
        # Convert BGR to RGB and to PIL
        from PIL import Image
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # Transform and batch
        x = transform(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            label_idx = int(np.argmax(probs))
            confidence = float(probs[label_idx])
            if labels and label_idx in labels:
                label = labels[label_idx]
            else:
                label = "theft" if label_idx == 1 else "normal"
            return label, confidence
    except Exception:
        return "unknown", 0.0


def process_stream(cap, source_name, model, args, classifier=None, transform=None, device=None):
    print("\n" + "=" * 70)
    print(f"▶ Processing: {source_name}")
    print("=" * 70)

    if not cap.isOpened():
        print(f"❌ Failed to open source: {source_name}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    buffer = deque(maxlen=PRE_FRAMES)
    writers = {}
    recording = defaultdict(bool)
    post_count = defaultdict(int)

    persons = defaultdict(lambda: {
        "pick_count": 0,
        "return_count": 0,
        "stability": 0,
        "state": "normal",
        "theft_count": 0,
    })

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True, conf=args.conf, verbose=False)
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

            for box, track_id, kp in zip(boxes, ids, keypoints):
                if len(kp) < 17:
                    continue

                left_wrist = kp[9]
                right_wrist = kp[10]
                left_hip = kp[11]
                right_hip = kp[12]
     
                if left_hip[0] <= 0 and right_hip[0] <= 0:
                    continue

                hip_center = ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)
                hand_distance = max(distance(left_wrist, hip_center), distance(right_wrist, hip_center))

                person = persons[track_id]
                is_theft = update_person(person, hand_distance, args.hide_distance, args.pick_frames, args.theft_frames)
                if is_theft:
                    theft_alert = True
                    
                    # Classifier is advisory only; pose theft must still trigger alerts.
                    cls_label, cls_conf = "pose_only", 0.0
                    if classifier is not None and transform is not None:
                        x1, y1, x2, y2 = box
                        crop = frame[y1:y2, x1:x2]

                        if crop.size > 0:
                            crop_resized = cv2.resize(crop, (224, 224))
                            cls_label, cls_conf = classify_crop(classifier, transform, crop_resized, device, getattr(args, "labels_map", None))
                    
                    should_record = args.save_clips and not recording[track_id]
                    
                    if should_record:
                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        clip_path = Path(args.save_dir) / f"theft_{source_name}_{track_id}_{timestamp}.mp4"
                        clip_writer = create_writer(clip_path, fps, width, height)
                        for buffered_frame in buffer:
                            clip_writer.write(buffered_frame)
                        writers[track_id] = clip_writer
                        recording[track_id] = True
                        post_count[track_id] = 0
                        if classifier is not None:
                            print(f"[INFO] Started theft clip: {clip_path} (pose + cls={cls_label}:{cls_conf:.2f})")
                        else:
                            print(f"[INFO] Started theft clip: {clip_path} (pose only)")
                        if args.save_screenshots:
                            screenshot_path = Path(args.save_dir) / f"screenshot_{source_name}_{track_id}_{timestamp}.jpg"
                            cv2.imwrite(str(screenshot_path), frame)
                            print(f"[INFO] Saved screenshot: {screenshot_path}")

                draw_person(display, box, track_id, hip_center, person["state"], person["theft_count"])

        if theft_alert:
            cv2.putText(display, "POSSIBLE THEFT DETECTED", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        for track_id, writer in list(writers.items()):
            if recording[track_id]:
                writer.write(display)
                post_count[track_id] += 1
                if post_count[track_id] > POST_FRAMES:
                    writer.release()
                    recording[track_id] = False
                    print(f"✅ Saved theft clip for ID {track_id}")

        buffer.append(display.copy())

        if args.show:
            cv2.imshow("Industry Theft AI", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    for writer in writers.values():
        if writer is not None:
            writer.release()


def process_video(video_path, model, args, classifier=None, transform=None, device=None):
    cap = cv2.VideoCapture(str(video_path))
    process_stream(cap, video_path.stem, model, args, classifier, transform, device)


def process_camera(camera_index, model, args, classifier=None, transform=None, device=None):
    cap = cv2.VideoCapture(camera_index)
    process_stream(cap, f"camera{camera_index}", model, args, classifier, transform, device)


def main():
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")

    model = YOLO(args.model)
    
    classifier, transform = None, None
    if args.classifier_model:
        classifier, transform = load_classifier(args.classifier_model, device)
        if classifier:
            print(f"✅ Loaded classifier: {args.classifier_model}")

    labels_file = args.labels_file or (str(Path(args.classifier_model).with_suffix(".labels.txt")) if args.classifier_model else None)
    args.labels_map = load_labels(labels_file)

    if args.camera_index is not None:
        process_camera(args.camera_index, model, args, classifier, transform, device)
    else:
        try:
            video_paths = list_videos(args.video_source)
        except ValueError as exc:
            raise SystemExit(exc)

        for video_path in video_paths:
            process_video(video_path, model, args, classifier, transform, device)

    if args.show:
        cv2.destroyAllWindows()

    print("\n🎉 ALL PROCESSED")


if __name__ == "__main__":
    main()
