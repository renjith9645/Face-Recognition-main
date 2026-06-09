import cv2
import os
from PIL import Image
import numpy as np

# -------------------------------
# Paths
# -------------------------------
dataset_path = "dataset"  # folder with captured faces
trainer_path = "trainer.yml"  # trained LBPH model
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# -------------------------------
# Setup face detector
# -------------------------------
face_detector = cv2.CascadeClassifier(cascade_path)

# -------------------------------
# Load trained recognizer
# -------------------------------
if not os.path.exists(trainer_path):
    print("No trained model found! Please capture & train first.")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(trainer_path)

# -------------------------------
# Build ID -> Name mapping
# -------------------------------
name_to_id = {}
for filename in os.listdir(dataset_path):
    name = filename.split(".")[0]
    if name not in name_to_id:
        name_to_id[name] = len(name_to_id)

id_to_name = {v: k for k, v in name_to_id.items()}

# -------------------------------
# Start live camera recognition
# -------------------------------
cam = cv2.VideoCapture(0)
cam.set(3, 640)
cam.set(4, 480)

print("Starting live recognition. Press ESC to exit.")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
        if confidence < 100:
            name = id_to_name.get(id, f"ID {id}")
            confidence_text = f"{round(100-confidence)}%"
        else:
            name = "Unknown"
            confidence_text = f"{round(100-confidence)}%"

        cv2.putText(frame, f"{name} ({confidence_text})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == 27:  # ESC to exit
        break

cam.release()
cv2.destroyAllWindows()
