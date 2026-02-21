import os
import cv2
import numpy as np

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
DATA_DIR = "data"
OUT_MODEL = "training_data.yml"
OUT_LABELS = "labels.txt"
FACE_SIZE = (200, 200)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise RuntimeError(f"Failed to load Haar cascade from {CASCADE_PATH}")

try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
except AttributeError as exc:
    raise RuntimeError(
        "cv2.face is unavailable. Install opencv-contrib-python to use LBPH."
    ) from exc

if not os.path.isdir(DATA_DIR):
    raise RuntimeError(
        f"Expected a dataset folder at '{DATA_DIR}'.\n"
        "Create it like data/Alice, data/Bob with images inside."
    )

label_names = []
images = []
labels = []

for name in sorted(os.listdir(DATA_DIR)):
    person_dir = os.path.join(DATA_DIR, name)
    if not os.path.isdir(person_dir):
        continue
    label_id = len(label_names)
    label_names.append(name)

    for filename in sorted(os.listdir(person_dir)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        path = os.path.join(person_dir, filename)
        image = cv2.imread(path)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if len(faces) == 0:
            continue
        x, y, w, h = faces[0]
        face_roi = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
        images.append(face_roi)
        labels.append(label_id)

if not images:
    raise RuntimeError(
        "No faces found. Make sure your images contain clear, front-facing faces."
    )

recognizer.train(images, np.array(labels))
recognizer.write(OUT_MODEL)

with open(OUT_LABELS, "w", encoding="utf-8") as labels_file:
    for idx, name in enumerate(label_names):
        labels_file.write(f"{idx},{name}\n")

print(f"Saved model to {OUT_MODEL} and labels to {OUT_LABELS}")
