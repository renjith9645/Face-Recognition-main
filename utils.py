import numpy as np
import cv2
from mtcnn import MTCNN
from keras_facenet import FaceNet

# ===============================
# INITIALIZE MODELS ONCE
# ===============================
detector = MTCNN()
embedder = FaceNet()

# ===============================
# FACE EXTRACTION
# ===============================
def extract_face(image, required_size=(160, 160)):
    """
    Detects a face using MTCNN and returns a resized face image.
    """
    # Convert BGR (OpenCV) → RGB (MTCNN expects RGB)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = detector.detect_faces(image_rgb)
    if len(results) == 0:
        return None

    # Take the first detected face
    x1, y1, width, height = results[0]['box']

    # Handle negative coordinates
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = x1 + width, y1 + height

    face = image_rgb[y1:y2, x1:x2]
    if face.size == 0:
        return None

    # Resize to FaceNet input size
    face = cv2.resize(face, required_size)

    return face


# ===============================
# FACE EMBEDDING
# ===============================
def get_embedding(face_pixels):
    """
    Generates a 512-D FaceNet embedding for a face image.
    """

    # Convert to float32
    face_pixels = face_pixels.astype('float32')

    # Standardization (IMPORTANT for FaceNet)
    mean, std = face_pixels.mean(), face_pixels.std()
    face_pixels = (face_pixels - mean) / (std + 1e-8)

    # Add batch dimension
    samples = np.expand_dims(face_pixels, axis=0)

    # Generate embedding
    embedding = embedder.embeddings(samples)[0]

    return embedding
