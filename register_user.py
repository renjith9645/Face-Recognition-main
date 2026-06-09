import cv2
import os
import numpy as np
from PIL import Image

# -------------------------------
# Paths and setup
# -------------------------------
dataset_path = "dataset"
trainer_path = "trainer.yml"
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

face_detector = cv2.CascadeClassifier(cascade_path)

# -------------------------------
# Capture 100 samples for a user
# -------------------------------
user_name = input("Enter user name: ").strip()
if user_name == "":
    print("Invalid name!")
    exit()

cam = cv2.VideoCapture(0)
cam.set(3, 640)
cam.set(4, 480)

count = 0
print("Look at the camera. Capturing 100 samples...")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f"Captured {count}/100", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imwrite(f"{dataset_path}/{user_name}.{count}.jpg", gray[y:y+h, x:x+w])

    cv2.imshow("Capturing Faces", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == 27 or count >= 100:  # ESC to exit early
        break

cam.release()
cv2.destroyAllWindows()
print(f"Captured 100 samples for {user_name} successfully.")

# -------------------------------
# Train LBPH recognizer
# -------------------------------
def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    face_samples = []
    ids = []
    name_to_id = {}
    next_id = 0

    for image_path in image_paths:
        name = os.path.split(image_path)[-1].split(".")[0]
        if name not in name_to_id:
            name_to_id[name] = next_id
            next_id += 1
        id = name_to_id[name]

        img = Image.open(image_path).convert("L")
        img_numpy = np.array(img, "uint8")
        faces = face_detector.detectMultiScale(img_numpy)
        for (x, y, w, h) in faces:
            face_samples.append(img_numpy[y:y+h, x:x+w])
            ids.append(id)

    return face_samples, ids, name_to_id

print("Training recognizer...")
faces, ids, name_to_id = get_images_and_labels(dataset_path)
if len(faces) == 0:
    print("No face samples found!")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(ids))
recognizer.write(trainer_path)
print(f"Training complete. {len(name_to_id)} users trained.")
print("Name to ID mapping:", name_to_id)
