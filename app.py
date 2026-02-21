import cv2
import json
import os
import time
from collections import deque

import numpy as np

try:
    import winsound
except Exception:  # pragma: no cover - optional on non-Windows
    winsound = None


DEFAULT_CONFIG = {
    "cascade_path": cv2.data.haarcascades + "haarcascade_frontalface_default.xml",
    "training_path": "training_data.yml",
    "labels_path": "labels.txt",
    "data_dir": "data",
    "snapshots_dir": "snapshots",
    "attendance_log": "attendance.csv",
    "camera_indices": [0, 1, 2, 3, -1],
    "face_size": [200, 200],
    "min_face_size": [30, 30],
    "recognition_threshold": 80.0,
    "log_cooldown_seconds": 10,
    "beep_on_recognize": True,
    "beep_freq": 880,
    "beep_ms": 80,
    "register_samples": 20,
    "register_every_n_frames": 3,
    "track_max_age": 15,
    "track_match_dist": 60,
    "analysis_every_n_frames": 5,
    "emotion_model": "",
    "emotion_model_config": "",
    "emotion_labels": [
        "neutral",
        "happiness",
        "surprise",
        "sadness",
        "anger",
        "disgust",
        "fear",
        "contempt",
    ],
    "emotion_input_size": [64, 64],
    "emotion_mean": [0, 0, 0],
    "emotion_scale": 1.0,
    "emotion_swap_rb": True,
    "emotion_grayscale": True,
    "age_model": "",
    "age_model_config": "",
    "age_labels": ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60-100"],
    "age_input_size": [227, 227],
    "age_mean": [78.4263, 87.7689, 114.8958],
    "age_scale": 1.0,
    "age_swap_rb": False,
    "gender_model": "",
    "gender_model_config": "",
    "gender_labels": ["female", "male"],
    "gender_input_size": [227, 227],
    "gender_mean": [78.4263, 87.7689, 114.8958],
    "gender_scale": 1.0,
    "gender_swap_rb": False,
}


def load_config(path="config.json"):
    config = dict(DEFAULT_CONFIG)
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            if isinstance(user_cfg, dict):
                config.update(user_cfg)
        except (OSError, json.JSONDecodeError):
            pass
    return config


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_labels(path):
    label_map = {}
    if not os.path.isfile(path):
        return label_map
    try:
        with open(path, "r", encoding="utf-8") as labels_file:
            for line in labels_file:
                line = line.strip()
                if not line:
                    continue
                label_id_str, name = line.split(",", 1)
                label_map[int(label_id_str)] = name
    except OSError:
        return {}
    return label_map


def save_labels(path, label_names):
    with open(path, "w", encoding="utf-8") as labels_file:
        for idx, name in enumerate(label_names):
            labels_file.write(f"{idx},{name}\n")


def get_face_roi(gray, face, face_size):
    x, y, w, h = face
    roi = gray[y : y + h, x : x + w]
    roi = cv2.resize(roi, tuple(face_size))
    roi = cv2.equalizeHist(roi)
    return roi


def detect_faces(gray, face_cascade, min_face_size):
    return face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=tuple(min_face_size),
    )


def train_model(data_dir, face_cascade, face_size, out_model, out_labels):
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError as exc:
        raise RuntimeError(
            "cv2.face is unavailable. Install opencv-contrib-python to use LBPH."
        ) from exc

    if not os.path.isdir(data_dir):
        raise RuntimeError(
            f"Expected a dataset folder at '{data_dir}'. "
            "Create it like data/Alice, data/Bob with images inside."
        )

    label_names = []
    images = []
    labels = []

    for name in sorted(os.listdir(data_dir)):
        person_dir = os.path.join(data_dir, name)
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
            faces = detect_faces(gray, face_cascade, DEFAULT_CONFIG["min_face_size"])
            if len(faces) == 0:
                continue
            # Pick largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            face_roi = get_face_roi(gray, face, face_size)
            images.append(face_roi)
            labels.append(label_id)

    if not images:
        raise RuntimeError(
            "No faces found. Make sure your images contain clear, front-facing faces."
        )

    recognizer.train(images, np.array(labels))
    recognizer.write(out_model)
    save_labels(out_labels, label_names)


def load_dnn_model(path, config_path=""):
    if not path:
        return None
    if not os.path.isfile(path):
        return None
    try:
        if config_path:
            if not os.path.isfile(config_path):
                return None
            net = cv2.dnn.readNet(path, config_path)
        else:
            net = cv2.dnn.readNet(path)
    except cv2.error:
        return None
    return net


def infer_classifier(
    net, face_bgr, input_size, mean, scale, swap_rb, labels, grayscale=False
):
    if net is None:
        return None
    if grayscale:
        face_gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        if len(mean) == 3:
            mean = [mean[0]]
        blob = cv2.dnn.blobFromImage(
            face_gray,
            scalefactor=scale,
            size=tuple(input_size),
            mean=tuple(mean),
            swapRB=False,
            crop=True,
        )
    else:
        blob = cv2.dnn.blobFromImage(
            face_bgr,
            scalefactor=scale,
            size=tuple(input_size),
            mean=tuple(mean),
            swapRB=swap_rb,
            crop=True,
        )
    net.setInput(blob)
    out = net.forward()
    if out.ndim == 2:
        out = out[0]
    idx = int(np.argmax(out))
    score = float(out[idx]) if len(out) > idx else 0.0
    label = labels[idx] if len(labels) > idx else str(idx)
    return label, score


class Tracker:
    def __init__(self, match_dist, max_age):
        self.match_dist = match_dist
        self.max_age = max_age
        self.next_id = 1
        self.tracks = {}

    def update(self, detections):
        now = time.time()
        results = []

        # Mark all tracks as unseen this frame
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["seen"] = False

        for det in detections:
            (x, y, w, h) = det
            cx, cy = x + w // 2, y + h // 2

            best_id = None
            best_dist = None
            for tid, t in self.tracks.items():
                tx, ty = t["centroid"]
                dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
                if dist <= self.match_dist and (best_dist is None or dist < best_dist):
                    best_dist = dist
                    best_id = tid

            if best_id is None:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "centroid": (cx, cy),
                    "last_seen": now,
                    "seen": True,
                }
            else:
                tid = best_id
                self.tracks[tid]["centroid"] = (cx, cy)
                self.tracks[tid]["last_seen"] = now
                self.tracks[tid]["seen"] = True

            results.append((tid, det))

        # Expire old tracks
        for tid in list(self.tracks.keys()):
            if now - self.tracks[tid]["last_seen"] > self.max_age:
                del self.tracks[tid]

        return results


def open_camera(indices):
    for idx in indices:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            return cap, idx
    return None, None


def log_attendance(path, name):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{timestamp},{name}\n"
    header = "timestamp,name\n"
    if not os.path.isfile(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(header)
            f.write(line)
    else:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def main():
    config = load_config()

    face_cascade = cv2.CascadeClassifier(config["cascade_path"])
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade from {config['cascade_path']}")

    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError as exc:
        raise RuntimeError(
            "cv2.face is unavailable. Install opencv-contrib-python to use LBPH."
        ) from exc

    has_training = False
    if os.path.isfile(config["training_path"]):
        try:
            recognizer.read(config["training_path"])
            has_training = True
        except cv2.error:
            has_training = False

    label_map = load_labels(config["labels_path"]) if has_training else {}

    emotion_net = load_dnn_model(
        config["emotion_model"], config["emotion_model_config"]
    )
    age_net = load_dnn_model(config["age_model"], config["age_model_config"])
    gender_net = load_dnn_model(
        config["gender_model"], config["gender_model_config"]
    )

    ensure_dir(config["data_dir"])
    ensure_dir(config["snapshots_dir"])

    cap, cam_index = open_camera(config["camera_indices"])
    if cap is None:
        raise RuntimeError(
            "Failed to open a camera. Update camera_indices or check permissions."
        )

    window_name = "Face Recognizer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    tracker = Tracker(
        match_dist=config["track_match_dist"],
        max_age=config["track_max_age"],
    )

    last_times = {}
    fps_times = deque(maxlen=30)
    track_attrs = {}

    registering = False
    register_name = None
    register_count = 0
    register_frame_mod = 0

    fullscreen = False

    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_index += 1

        now = time.time()
        fps_times.append(now)
        if len(fps_times) >= 2:
            fps = (len(fps_times) - 1) / (fps_times[-1] - fps_times[0])
        else:
            fps = 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, face_cascade, config["min_face_size"])
        tracks = tracker.update(faces)
        active_ids = set(tracker.tracks.keys())
        for tid in list(track_attrs.keys()):
            if tid not in active_ids:
                del track_attrs[tid]

        run_analysis = (frame_index % config["analysis_every_n_frames"]) == 0

        for tid, (x, y, w, h) in tracks:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)

            name = "Unknown"
            confidence = 999.0
            if has_training:
                face_roi = get_face_roi(gray, (x, y, w, h), config["face_size"])
                label, confidence = recognizer.predict(face_roi)
                if confidence < config["recognition_threshold"]:
                    name = label_map.get(label, f"Person {label}")

            if tid not in track_attrs:
                track_attrs[tid] = {
                    "emotion": None,
                    "emotion_score": 0.0,
                    "age": None,
                    "age_score": 0.0,
                    "gender": None,
                    "gender_score": 0.0,
                }

            if run_analysis and (emotion_net or age_net or gender_net):
                face_bgr = frame[y : y + h, x : x + w]
                if face_bgr.size > 0:
                    if emotion_net is not None:
                        result = infer_classifier(
                            emotion_net,
                            face_bgr,
                            config["emotion_input_size"],
                            config["emotion_mean"],
                            config["emotion_scale"],
                            config["emotion_swap_rb"],
                            config["emotion_labels"],
                            config["emotion_grayscale"],
                        )
                        if result is not None:
                            track_attrs[tid]["emotion"], track_attrs[tid]["emotion_score"] = result

                    if age_net is not None:
                        result = infer_classifier(
                            age_net,
                            face_bgr,
                            config["age_input_size"],
                            config["age_mean"],
                            config["age_scale"],
                            config["age_swap_rb"],
                            config["age_labels"],
                        )
                        if result is not None:
                            track_attrs[tid]["age"], track_attrs[tid]["age_score"] = result

                    if gender_net is not None:
                        result = infer_classifier(
                            gender_net,
                            face_bgr,
                            config["gender_input_size"],
                            config["gender_mean"],
                            config["gender_scale"],
                            config["gender_swap_rb"],
                            config["gender_labels"],
                        )
                        if result is not None:
                            track_attrs[tid]["gender"], track_attrs[tid]["gender_score"] = result

            attrs = track_attrs.get(tid, {})
            extra = []
            if attrs.get("emotion"):
                extra.append(f"emo:{attrs['emotion']}")
            if attrs.get("age"):
                extra.append(f"age:{attrs['age']}")
            if attrs.get("gender"):
                extra.append(f"{attrs['gender']}")
            extra_text = " " + " ".join(extra) if extra else ""

            label_text = (
                f"#{tid} {name} {confidence:.1f}{extra_text}"
                if name != "Unknown"
                else f"#{tid} {name}{extra_text}"
            )
            cv2.putText(
                frame,
                label_text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 0),
                2,
            )

            # Attendance logging + notification
            if name != "Unknown":
                last = last_times.get(name, 0)
                if now - last > config["log_cooldown_seconds"]:
                    log_attendance(config["attendance_log"], name)
                    last_times[name] = now
                    if config["beep_on_recognize"] and winsound is not None:
                        winsound.Beep(config["beep_freq"], config["beep_ms"])

        # Registration capture
        if registering and len(faces) > 0:
            register_frame_mod += 1
            if register_frame_mod % config["register_every_n_frames"] == 0:
                face = max(faces, key=lambda f: f[2] * f[3])
                face_roi = get_face_roi(gray, face, config["face_size"])
                person_dir = os.path.join(config["data_dir"], register_name)
                ensure_dir(person_dir)
                fname = f"{register_name}_{int(time.time()*1000)}.jpg"
                cv2.imwrite(os.path.join(person_dir, fname), face_roi)
                register_count += 1

            if register_count >= config["register_samples"]:
                registering = False

        # HUD
        hud = [
            f"FPS: {fps:.1f}",
            f"Faces: {len(faces)}",
            f"Cam: {cam_index}",
            f"Model: {'loaded' if has_training else 'missing'}",
        ]
        hud.append(f"Emotion: {'on' if emotion_net else 'off'}")
        hud.append(f"Age: {'on' if age_net else 'off'}")
        hud.append(f"Gender: {'on' if gender_net else 'off'}")
        if registering:
            hud.append(f"Registering: {register_name} ({register_count}/{config['register_samples']})")
        for i, line in enumerate(hud):
            cv2.putText(
                frame,
                line,
                (10, 25 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(
                window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
            )
        if key == ord("s"):
            snap_name = os.path.join(
                config["snapshots_dir"], f"snapshot_{int(time.time()*1000)}.jpg"
            )
            cv2.imwrite(snap_name, frame)
        if key == ord("r") and not registering:
            register_name = input("Enter name for registration: ").strip()
            if register_name:
                registering = True
                register_count = 0
                register_frame_mod = 0
        if key == ord("t"):
            train_model(
                config["data_dir"],
                face_cascade,
                config["face_size"],
                config["training_path"],
                config["labels_path"],
            )
            recognizer.read(config["training_path"])
            has_training = True
            label_map = load_labels(config["labels_path"])
        if key == ord("c"):
            cap.release()
            # rotate camera list: move current to end and reopen
            indices = config["camera_indices"]
            if cam_index in indices:
                idx = indices.index(cam_index)
                indices = indices[idx + 1 :] + indices[: idx + 1]
            cap, cam_index = open_camera(indices)
            if cap is None:
                raise RuntimeError("No camera available after cycling.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
