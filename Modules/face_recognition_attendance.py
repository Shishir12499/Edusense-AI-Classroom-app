import pickle
import re
from pathlib import Path

import cv2
import numpy as np

from Modules.attendance import mark_attendance

STUDENT_IMAGES_DIR = Path("student_images")
ENCODINGS_DIR = Path("encodings")
ENCODINGS_FILE = ENCODINGS_DIR / "face_encodings.pkl"
OPENCV_MODEL_FILE = ENCODINGS_DIR / "lbph_face_model.yml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

try:
    import face_recognition
except ImportError:
    face_recognition = None


def _ensure_directories():
    STUDENT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ENCODINGS_DIR.mkdir(parents=True, exist_ok=True)


def _safe_filename_part(value):
    value = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip())
    return value.strip("_") or "student"


def save_student_image(uploaded_file, student_id, student_name):
    _ensure_directories()

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise ValueError("Upload a JPG, JPEG, or PNG image.")

    filename = f"{_safe_filename_part(student_id)}_{_safe_filename_part(student_name)}{suffix}"
    image_path = STUDENT_IMAGES_DIR / filename

    with image_path.open("wb") as handle:
        handle.write(uploaded_file.getbuffer())

    return image_path


def uploaded_image_has_face(uploaded_file):
    file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        return False

    encoding, _ = _image_embedding(image)
    return encoding is not None


def has_student_encoding(face_data, student_id):
    student_id = str(student_id)
    return any(str(face["student_id"]) == student_id for face in face_data.get("faces", []))


def _student_from_filename(path):
    stem = path.stem
    if "_" not in stem:
        return None

    student_id, name = stem.split("_", 1)
    student_id = student_id.strip()
    name = name.replace("_", " ").strip()

    if not student_id:
        return None

    return {"student_id": student_id, "name": name or student_id}


def _face_cascade():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


def _opencv_face_locations(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = _face_cascade().detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(55, 55))
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]


def _preprocess_face(image, face_location, size=(160, 160)):
    x, y, w, h = face_location
    padding_x = int(w * 0.12)
    padding_y = int(h * 0.18)
    left = max(0, x - padding_x)
    top = max(0, y - padding_y)
    right = min(image.shape[1], x + w + padding_x)
    bottom = min(image.shape[0], y + h + padding_y)
    face = image[top:bottom, left:right]

    if face.size == 0:
        return None

    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _augment_face(face):
    return [
        face,
        cv2.convertScaleAbs(face, alpha=1.08, beta=8),
        cv2.convertScaleAbs(face, alpha=0.92, beta=-8),
        cv2.GaussianBlur(face, (3, 3), 0),
    ]


def _opencv_embedding(image, face_location):
    gray = _preprocess_face(image, face_location, size=(100, 100))
    if gray is None:
        return None

    embedding = gray.astype("float32").flatten()
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return None
    return embedding / norm


def _image_embedding(image):
    if face_recognition is not None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)
        if encodings:
            return encodings[0], "face_recognition"
        return None, "face_recognition"

    locations = _opencv_face_locations(image)
    if not locations:
        return None, "opencv"

    largest_face = max(locations, key=lambda item: item[2] * item[3])
    backend = "opencv_lbph" if hasattr(cv2, "face") else "opencv"
    return _opencv_embedding(image, largest_face), backend


def build_face_encodings(force_rebuild=False):
    _ensure_directories()

    if ENCODINGS_FILE.exists() and not force_rebuild:
        return load_face_encodings()

    known_faces = []
    training_faces = []
    training_labels = []
    backend = "face_recognition" if face_recognition is not None else "opencv_lbph" if hasattr(cv2, "face") else "opencv"

    for image_path in sorted(STUDENT_IMAGES_DIR.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        student = _student_from_filename(image_path)
        if student is None:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        if backend == "face_recognition":
            encoding, backend = _image_embedding(image)
            if encoding is None:
                continue

            known_faces.append({
                "student_id": student["student_id"],
                "name": student["name"],
                "encoding": encoding,
            })
            continue

        locations = _opencv_face_locations(image)
        if not locations:
            continue

        largest_face = max(locations, key=lambda item: item[2] * item[3])
        encoding = _opencv_embedding(image, largest_face)
        face_crop = _preprocess_face(image, largest_face)
        if encoding is None or face_crop is None:
            continue

        label = len(known_faces)
        known_faces.append({
            "student_id": student["student_id"],
            "name": student["name"],
            "encoding": encoding,
            "label": label,
        })

        for augmented_face in _augment_face(face_crop):
            training_faces.append(augmented_face)
            training_labels.append(label)

    if backend == "opencv_lbph" and training_faces:
        recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        recognizer.train(training_faces, np.array(training_labels, dtype=np.int32))
        recognizer.save(str(OPENCV_MODEL_FILE))

    with ENCODINGS_FILE.open("wb") as handle:
        pickle.dump({"backend": backend, "faces": known_faces}, handle)

    return {"backend": backend, "faces": known_faces}


def load_face_encodings():
    _ensure_directories()

    if not ENCODINGS_FILE.exists():
        return build_face_encodings(force_rebuild=True)

    with ENCODINGS_FILE.open("rb") as handle:
        data = pickle.load(handle)

    if isinstance(data, dict) and "faces" in data:
        if data.get("backend") == "opencv" and hasattr(cv2, "face"):
            return build_face_encodings(force_rebuild=True)
        return data

    return {"backend": "opencv", "faces": data if isinstance(data, list) else []}


def _match_face(encoding, known_faces, backend):
    if not known_faces:
        return None

    known_encodings = [face["encoding"] for face in known_faces]

    if backend == "face_recognition" and face_recognition is not None:
        distances = face_recognition.face_distance(known_encodings, encoding)
        best_index = int(np.argmin(distances))
        if distances[best_index] <= 0.5:
            return known_faces[best_index]
        return None

    distances = [float(np.linalg.norm(known_encoding - encoding)) for known_encoding in known_encodings]
    best_index = int(np.argmin(distances))
    if distances[best_index] <= 0.55:
        return known_faces[best_index]
    return None


def _load_lbph_model():
    if not hasattr(cv2, "face") or not OPENCV_MODEL_FILE.exists():
        return None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(OPENCV_MODEL_FILE))
    return recognizer


def _match_lbph_face(face_crop, known_faces):
    recognizer = _load_lbph_model()
    if recognizer is None or not known_faces:
        return None

    label, confidence = recognizer.predict(face_crop)
    label_matches = [face for face in known_faces if int(face.get("label", -1)) == int(label)]
    if label_matches and confidence <= 95:
        return label_matches[0], confidence

    return None, confidence


def recognize_faces(frame):
    data = load_face_encodings()
    known_faces = data.get("faces", [])
    backend = data.get("backend", "opencv")
    recognized_students = []
    unknown_count = 0

    if backend == "face_recognition" and face_recognition is not None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        for (top, right, bottom, left), encoding in zip(locations, encodings):
            student = _match_face(encoding, known_faces, backend)
            if student:
                recognized_students.append(student)
                label = f"{student['student_id']} - {student['name']}"
                color = (255, 180, 0)
            else:
                unknown_count += 1
                label = "Unknown face"
                color = (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, label, (left, max(20, top - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        return frame, _unique_students(recognized_students), unknown_count

    if backend == "opencv_lbph" and not OPENCV_MODEL_FILE.exists():
        data = build_face_encodings(force_rebuild=True)
        known_faces = data.get("faces", [])

    for x, y, w, h in _opencv_face_locations(frame):
        if backend == "opencv_lbph":
            face_crop = _preprocess_face(frame, (x, y, w, h))
            match_result = _match_lbph_face(face_crop, known_faces) if face_crop is not None else None
            student = match_result[0] if match_result else None
        else:
            encoding = _opencv_embedding(frame, (x, y, w, h))
            student = _match_face(encoding, known_faces, backend) if encoding is not None else None

        if student:
            recognized_students.append(student)
            label = f"{student['student_id']} - {student['name']}"
            color = (255, 180, 0)
        else:
            unknown_count += 1
            label = "Unknown face"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return frame, _unique_students(recognized_students), unknown_count


def _unique_students(students):
    unique = {}
    for student in students:
        unique[str(student["student_id"])] = student
    return list(unique.values())


def mark_recognized_attendance(recognized_students):
    messages = []
    marked_ids = set()

    for student in recognized_students:
        student_id = str(student["student_id"])
        if student_id in marked_ids:
            continue

        status, message = mark_attendance(student_id)
        messages.append((status, message))
        marked_ids.add(student_id)

    return messages
