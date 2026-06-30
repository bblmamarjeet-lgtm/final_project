import cv2
import numpy as np
import time
import yagmail
from playsound import playsound
import threading

# ================== CONFIG ==================
EMAIL_SENDER = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"
EMAIL_RECEIVER = "receiver_email@gmail.com"

ALARM_SOUND = "alarm.mp3"  
SAVE_PATH = "intruder.jpg"
# ===========================================

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcat thna for t efir tuscade_frontalface_default.xml'
)
# Email setup
yag = yagmail.SMTP(EMAIL_SENDER, EMAIL_PASSWORD)


# Alarm function (threaded)
def play_alarm():
    playsound(ALARM_SOUND)


# Send alert
def send_alert(image_path):
    try:
        yag.send(
            to=EMAIL_RECEIVER,
            subject="🚨 ALERT: Suspicious Activity Detected!",
            contents="Motion/person detected in CCTV camera.",
            attachments=image_path 
        )
        print("📧 Alert sent!")
    except Exception as e:
        print("Email error:", e)
        


def get_camera():
    for i in range(3):

        cap = cv2.VideoCapture(i)

        if cap.isOpened():
            print(f"Camera found at index {i}")
            return cap
    return None


cap = get_camera()

if cap is None:
    print("❌ No camera found")
    exit()

# Background subtractor (motion detection)
fgbg = cv2.createBackgroundSubtractorMOG2()

alert_sent = False
# for the issue will 

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ========== MOTION DETECTION ==========
    fgmask = fgbg.apply(frame)

    _, thresh = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    motion_pixels = np.sum(thresh == 255)

    # ========== FACE DETECTION ==========

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Draw faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # ========== SUSPICIOUS CONDITION ==========
    if motion_pixels > 5000 and len(faces) > 0:

        cv2.putText(frame, "⚠️ Suspicious Activity!", (20, 50),
                    

                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Save image
        cv2.imwrite(SAVE_PATH, frame)
        if not alert_sent:
            alert_sent = True

            # Play alarm (non-blocking)
            threading.Thread(target=play_alarm).start()

            # Send alert
            threading.Thread(target=send_alert, args=(SAVE_PATH,)).start()


    else:
        alert_sent = False

    # Show feed
    cv2.imshow("CCTV Monitor", frame)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
