import argparse
import datetime
import os
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Live theft detection from webcam or video file.")
    parser.add_argument("--source", default=0, help="Webcam index or video file path.")
    parser.add_argument("--model", default="yolov8n-pose.pt", help="YOLO pose model path.")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold.")
    parser.add_argument("--hide-distance", type=float, default=70.0, help="Distance threshold for hiding motion.")
    parser.add_argument("--pick-frames", type=int, default=5, help="Frames a hand must stay away to mark pick state.")
    parser.add_argument("--theft-frames", type=int, default=5, help="Frames a hand must return to mark theft state.")
    parser.add_argument("--save-dir", default="clips/live", help="Folder to save theft clips and screenshots.")
    parser.add_argument("--video-save", action="store_true", help="Save a short theft video clip when theft is detected.")
    parser.add_argument("--screenshot", action="store_true", help="Save a screenshot when theft is detected.")
    return parser.parse_args()


def distance(p1, p2):
    return ((float(p1[0]) - float(p2[0])) ** 2 + (float(p1[1]) - float(p2[1])) ** 2) ** 0.5


def update_person(person, hand_distance, hide_distance, pick_frames, theft_frames):
    if hand_distance > hide_distance:
        person["pick_count"] += 1
        person["return_count"] = 0
    else:
        person["return_count"] += 1

    if person["state"] == "normal" and person["pick_count"] >= pick_frames:
        person["state"] = "picked"

    if person["state"] == "picked" and person["return_count"] >= theft_frames:
        person["state"] = "theft"
        person["theft_count"] += 1
        person["pick_count"] = 0
        person["return_count"] = 0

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


def main():
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    source = args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    model = YOLO(args.model)
    buffer_frames = []
    max_buffer = 50
    persons = {}
    writers = {}
    recording = {}
    post_frames = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        height, width = frame.shape[:2]
        display = frame.copy()
        theft_alert = False

        results = model.track(frame, persist=True, conf=args.conf, verbose=False)
        if results and results[0].boxes is not None and results[0].keypoints is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            ids = results[0].boxes.id.int().cpu().tolist()
            keypoints = results[0].keypoints.xy.cpu().numpy()

            for box, track_id, kpts in zip(boxes, ids, keypoints):
                if len(kpts) < 17:
                    continue

                left_wrist = kpts[9]
                right_wrist = kpts[10]
                left_hip = kpts[11]
                right_hip = kpts[12]
                if left_hip[0] <= 0 and right_hip[0] <= 0:
                    continue

                hip_center = ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)
                hand_distance = max(distance(left_wrist, hip_center), distance(right_wrist, hip_center))

                person = persons.setdefault(track_id, {
                    "pick_count": 0,
                    "return_count": 0,
                    "state": "normal",
                    "theft_count": 0,
                })

                is_theft = update_person(person, hand_distance, args.hide_distance, args.pick_frames, args.theft_frames)
                if is_theft:
                    theft_alert = True
                    if not recording.get(track_id, False) and args.video_save:
                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        clip_path = save_dir / f"theft_{track_id}_{timestamp}.mp4"
                        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), max(int(cap.get(cv2.CAP_PROP_FPS) or 20), 10), (width, height))
                        for f in buffer_frames:
                            writer.write(f)
                        writers[track_id] = writer
                        recording[track_id] = True
                        post_frames[track_id] = 0
                        print(f"🚨 Started theft clip: {clip_path}")

                draw_person(display, box, track_id, hip_center, person["state"], person["theft_count"])

        if theft_alert:
            cv2.putText(display, "THEFT DETECTED", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            if args.screenshot:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                screenshot_path = save_dir / f"screenshot_{ts}.jpg"
                cv2.imwrite(str(screenshot_path), frame)
                print(f"📸 Saved screenshot: {screenshot_path}")

        for track_id, writer in list(writers.items()):
            if recording.get(track_id, False):
                writer.write(display)
                post_frames[track_id] += 1
                if post_frames[track_id] > 50:
                    writer.release()
                    recording[track_id] = False
                    print(f"✅ Finished theft clip for ID {track_id}")

        buffer_frames.append(display.copy())
        if len(buffer_frames) > max_buffer:
            buffer_frames.pop(0)

        cv2.imshow("Live Theft Detector", display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    for writer in writers.values():
        if writer is not None:
        
            writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
