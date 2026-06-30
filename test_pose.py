from ultralytics import YOLO
import cv2
import os

# =========================================================
# VIDEO FOLDER PATH
# =========================================================
DATASET_PATH = r"C:\dataset\tran\Hyding"

# =========================================================
# LOAD YOLO POSE MODEL
# =========================================================
model = YOLO("yolov8n-pose.pt")

# =========================================================
# SUPPORTED VIDEO FORMATS
# =========================================================
video_extensions = (".mp4", ".avi", ".mov", ".mkv")

# =========================================================
# GET ALL VIDEOS FROM FOLDER
# =========================================================
video_files = [
    f for f in os.listdir(DATASET_PATH)
    if f.lower().endswith(video_extensions)
]

# =========================================================
# CHECK VIDEOS EXIST
# =========================================================
if len(video_files) == 0:
    print("❌ No video files found")
    print("📂 Folder:", DATASET_PATH)
    exit()

print(f"✅ Total Videos Found: {len(video_files)}")

# =========================================================
# PROCESS VIDEOS ONE BY ONE
# =========================================================
for video_name in video_files:

    video_path = os.path.join(DATASET_PATH, video_name)

    print("\n=================================================")
    print(f"🎥 Processing Video: {video_name}")
    print("📂 Path:", video_path)
    print("=================================================")

    # =====================================================
    # OPEN VIDEO
    # =====================================================
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Could not open: {video_name}")
        continue

    # =====================================================
    # VIDEO INFO
    # =====================================================
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"🎥 Resolution: {width}x{height}")
    print(f"⚡ FPS: {fps:.2f}")

    # =====================================================
    # FRAME LOOP
    # =====================================================
    while True:

        # Read frame
        ret, frame = cap.read()

        # End of video
        if not ret:
            print(f"✅ Finished: {video_name}")
            break

        # =================================================
        # YOLO POSE DETECTION
        # =================================================
        results = model(frame, conf=0.4)

        # =================================================
        # DRAW KEYPOINTS + SKELETON
        # =================================================
        annotated = results[0].plot()

        # =================================================
        # SHOW OUTPUT
        # =================================================
        cv2.imshow("YOLO Pose Detection", annotated)

        # =================================================
        # KEYBOARD CONTROLS
        # =================================================
        key = cv2.waitKey(1) & 0xFF

        # ESC = Exit Full Program
        if key == 27:
            print("🛑 Program Stopped by User")
            cap.release()
            cv2.destroyAllWindows()
            exit()

        # N = Next Video
        elif key == ord('n'):
            print(f"⏭ Skipped: {video_name}")
            break

    # =====================================================
    # RELEASE CURRENT VIDEO
    # =====================================================
    cap.release()

# =========================================================
# CLOSE WINDOWS
# =========================================================
cv2.destroyAllWindows()

print("\n✅ All Videos Processed Successfully")