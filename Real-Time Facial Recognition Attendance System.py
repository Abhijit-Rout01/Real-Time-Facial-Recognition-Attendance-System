import csv
import os
from datetime import datetime

import cv2
import face_recognition
import numpy as np

KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
TOLERANCE = 0.5        
SCALE = 0.25           
PROCESS_EVERY_N = 2    


def load_known_faces(directory):
    """Load images and compute 128-d face encodings once (preloading)."""
    encodings, names = [], []
    for file in os.listdir(directory):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        image = face_recognition.load_image_file(os.path.join(directory, file))
        faces = face_recognition.face_encodings(image)
        if not faces:
            print(f"[WARN] No face found in {file}, skipping.")
            continue
        encodings.append(faces[0])
        names.append(os.path.splitext(file)[0])
    print(f"[INFO] Loaded {len(names)} known faces: {names}")
    return encodings, names


def init_csv(path):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(["Name", "Date", "Time"])


def load_today_marked(path):
    """Read CSV and return set of names already marked today (duplicate prevention)."""
    today = datetime.now().strftime("%Y-%m-%d")
    marked = set()
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Date"] == today:
                marked.add(row["Name"])
    return marked


def mark_attendance(name, marked, path):
    if name in marked:
        return False
    now = datetime.now()
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
    marked.add(name)
    print(f"[ATTENDANCE] {name} marked at {now.strftime('%H:%M:%S')}")
    return True


def main():
    known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR)
    if not known_encodings:
        print("[ERROR] known_faces/ me koi valid image nahi mili.")
        return

    init_csv(ATTENDANCE_FILE)
    marked_today = load_today_marked(ATTENDANCE_FILE)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
    face_locations, face_names = [], []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % PROCESS_EVERY_N == 0:
            small = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)
            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_small)
            encodings = face_recognition.face_encodings(rgb_small, face_locations)

            face_names = []
            for enc in encodings:
                distances = face_recognition.face_distance(known_encodings, enc)
                best = int(np.argmin(distances))
                if distances[best] <= TOLERANCE:
                    name = known_names[best]
                    mark_attendance(name, marked_today, ATTENDANCE_FILE)
                else:
                    name = "Unknown"
                face_names.append(name)

        frame_count += 1

     
        inv = int(1 / SCALE)
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top, right, bottom, left = top * inv, right * inv, bottom * inv, left * inv
            color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 28), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Attendance System - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()