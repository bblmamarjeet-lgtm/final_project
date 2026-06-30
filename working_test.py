import os
import cv2
import numpy as np
import math
import mss
import time
import datetime
import json
from ultralytics import YOLO
from collections import defaultdict, deque

# ================= PATHS =================
MODEL_POSE_PATH = "yolov8n-pose.pt"
CLS_MODEL_PATH = r"C:\action_training\runs\classify\train\weights\best.pt"
SAVE_DIR = r"C:\Users\LENOVO\Desktop\Ai clips"
CONFIG_FILE = "roi_config.json"

os.makedirs(SAVE_DIR, exist_ok=True)

# ================= SETTINGS =================
POSE_CONF = 0.4
FPS = 20
DELAY_MS = 1

PICK_FRAMES = 3
EXIT_FRAMES = 3
CONCEAL_FRAMES = FPS * 3
CONCEAL_DISTANCE = 45

PRE_FRAMES = FPS * 10
POST_FRAMES = FPS * 10

CLS_THRESHOLD = 0.7
CLS_SKIP = 8

# ================= HELPERS =================
def dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def valid(p):
    return p is not None and float(p[0]) > 0 and float(p[1]) > 0

def inside_roi(p, rr):
    box = cv2.boxPoints(rr).astype(np.float32)
    return cv2.pointPolygonTest(box, (float(p[0]), float(p[1])), False) >= 0

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

# ================= LOAD MODELS =================
pose_model = YOLO(MODEL_POSE_PATH)
cls_model = YOLO(CLS_MODEL_PATH)

# ================= ROI SELECT =================
with mss.mss() as sct:
    monitor = sct.monitors[1]
    img = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

roi = cv2.selectROI("Select ROI", frame)
cv2.destroyAllWindows()

rr = ((roi[0]+roi[2]/2, roi[1]+roi[3]/2), (roi[2], roi[3]), 0)

# ================= MEMORY =================
pick = defaultdict(int)
exit_c = defaultdict(int)
conceal = defaultdict(int)

picked = defaultdict(bool)
exited = defaultdict(bool)

buffer = deque(maxlen=PRE_FRAMES)
recording = defaultdict(bool)
post = defaultdict(int)
writers = {}

cls_skip = defaultdict(int)
cls_label = defaultdict(lambda: "idle")
cls_conf = defaultdict(float)

# ================= LOOP =================
print("✅ Running... ESC to stop")

with mss.mss() as sct:
    while True:
        img = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        out = frame.copy()

        res = pose_model.track(frame, persist=True, conf=POSE_CONF, verbose=False)

        if res and res[0].keypoints is not None and res[0].boxes is not None and res[0].boxes.id is not None:
            r = res[0]

            id_box = {}
            for b, tid in zip(r.boxes.xyxy, r.boxes.id):
                id_box[int(tid.item())] = [int(x) for x in b.tolist()]

            for kpts, tid in zip(r.keypoints.xy, r.boxes.id):
                tid = int(tid.item())

                lw = kpts[9]
                lh = kpts[11]
                rh = kpts[12]

                if not valid(lw): continue

                hip = ((lh[0]+rh[0])/2, (lh[1]+rh[1])/2)

                in_roi = inside_roi(lw, rr)

                # PICK
                pick[tid] = pick[tid]+1 if in_roi else 0
                if pick[tid] > PICK_FRAMES:
                    picked[tid] = True

                # EXIT
                if picked[tid] and not in_roi:
                    exit_c[tid] += 1
                if exit_c[tid] > EXIT_FRAMES:
                    exited[tid] = True

                # CONCEAL
                conceal_zone = False
                if exited[tid]:
                    conceal_zone = dist(lw, hip) < CONCEAL_DISTANCE

                if conceal_zone:
                    conceal[tid] += 1
                else:
                    conceal[tid] = max(0, conceal[tid]-1)

                suspicious = conceal[tid] > CONCEAL_FRAMES

                # CLASSIFIER
                final = False
                if suspicious and tid in id_box:
                    cls_skip[tid] += 1
                    if cls_skip[tid] >= CLS_SKIP:
                        cls_skip[tid] = 0
                        x1,y1,x2,y2 = id_box[tid]
                        crop = frame[y1:y2, x1:x2]

                        if crop.size > 0:
                            crop = cv2.resize(crop,(224,224))
                            pred = cls_model(crop, verbose=False)[0]
                            probs = pred.probs.data.cpu().numpy()
                            idx = int(np.argmax(probs))
                            cls_label[tid] = pred.names[idx]
                            cls_conf[tid] = float(probs[idx])

                    if cls_label[tid]=="suspicious" and cls_conf[tid]>CLS_THRESHOLD:
                        final = True

                # DRAW
                color = (0,255,0)
                if final:
                    color = (0,0,255)

                if tid in id_box:
                    x1,y1,x2,y2 = id_box[tid]
                    cv2.rectangle(out,(x1,y1),(x2,y2),color,2)

                cv2.circle(out,(int(lw[0]),int(lw[1])),6,color,-1)

                cv2.putText(out,f"ID {tid}",(20,40+tid*20),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

                # SAVE CLIP
                if final and not recording[tid]:
                    ts = datetime.datetime.now().strftime("%H%M%S")
                    path = os.path.join(SAVE_DIR, f"theft_{tid}_{ts}.mp4")

                    h,w = frame.shape[:2]
                    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS,(w,h))
                    writers[tid] = vw

                    for f in buffer:
                        vw.write(f)

                    recording[tid] = True
                    post[tid] = 0
                    print("🚨 Saved:", path)

                if recording[tid]:
                    writers[tid].write(out)
                    post[tid] += 1

                    if post[tid] > POST_FRAMES:
                        writers[tid].release()
                        recording[tid] = False

        buffer.append(out.copy())

        cv2.imshow("THEFT AI", out)
        if cv2.waitKey(DELAY_MS) == 27:
            break

# CLEANUP
for w in writers.values():
    try:
        w.release()
    except:
        pass

cv2.destroyAllWindows()