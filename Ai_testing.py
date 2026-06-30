import cv2
import os

# =========================================================
# INPUT FOLDER (VIDEOS)
# =========================================================
INPUT_FOLDER = r"C:\dataset\val"

# =========================================================
# OUTPUT FOLDER (FRAMES)
# =========================================================
OUTPUT_FOLDER = r"C:\dataset\val\frames"

# Create output folder if not exists
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =========================================================
# SUPPORTED VIDEO FORMATS
# =========================================================
video_extensions = (".mp4", ".avi", ".mov", ".mkv")

# =========================================================
# GET ALL VIDEO FILES
# =========================================================
video_files = [
    f for f in os.listdir(INPUT_FOLDER)
    if f.lower().endswith(video_extensions)
]

# =========================================================
# CHECK VIDEOS
# =========================================================
if len(video_files) == 0:
    print("❌ No video files found")
    print("📂 Folder:", INPUT_FOLDER)
    exit()

print(f"✅ Total Videos Found: {len(video_files)}")

# =========================================================
# GLOBAL FRAME COUNTER
# =========================================================
global_frame_count = 0

# =========================================================
# PROCESS EACH VIDEO
# =========================================================
for video_name in video_files:

    video_path = os.path.join(INPUT_FOLDER, video_name)

    print("\n======================================")
    print(f"🎥 Processing: {video_name}")
    print("======================================")

    # =====================================================
    # OPEN VIDEO
    # =====================================================
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Could not open: {video_name}")
        continue

    frame_count = 0

    # =====================================================
    # READ FRAMES
    # =====================================================
    while True:

        ret, frame = cap.read()

        # End of video
        if not ret:
            break

        # =================================================
        # SAVE FRAME
        # =================================================
        frame_filename = f"frame_{global_frame_count:06d}.jpg"

        frame_path = os.path.join(OUTPUT_FOLDER, frame_filename)

        cv2.imwrite(frame_path, frame)

        frame_count += 1
        global_frame_count += 1

        # =================================================
        # SHOW FRAME
        # =================================================
        cv2.imshow("Frame Extraction", frame)

        # ESC = STOP
        if cv2.waitKey(1) & 0xFF == 27:
            print("🛑 Stopped by User")
            cap.release()
            cv2.destroyAllWindows()
            exit()

    # =====================================================
    # RELEASE VIDEO
    # =====================================================
    cap.release()

    print(f"✅ Total Frames Saved: {frame_count}")

# =========================================================
# CLOSE WINDOWS
# =========================================================
cv2.destroyAllWindows()

print("\n✅ All Videos Converted Into Frames Successfully")
print("📂 Saved Frames Folder:", OUTPUT_FOLDER)