
import winsound
import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from flask import Flask, jsonify
from flask_cors import CORS

state_lock = threading.Lock()
shared_state = {
    "status": "starting",
    "ear": 0.0,
    "mar": 0.0,
    "baseline_ear": 0.0,
    "alert_count": 0,
    "session_log": [],
}

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [61, 291, 39, 181, 0, 17]


def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye_points, w, h):
    coords = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_points]
    p1, p2, p3, p4, p5, p6 = coords
    return (euclidean(p2, p6) + euclidean(p3, p5)) / (2.0 * euclidean(p1, p4) + 1e-6)


def mouth_aspect_ratio(landmarks, mouth_points, w, h):
    coords = [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_points]
    left, right, top1, bottom1, top2, bottom2 = coords
    return (euclidean(top1, bottom1) + euclidean(top2, bottom2)) / (2.0 * euclidean(left, right) + 1e-6)


def detection_loop():
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)

    CALIBRATION_SECONDS = 5
    calib_start = time.time()
    calib_ear_values = []
    calibrated = False
    normal_ear = 0.28
    EAR_DROP_RATIO = 0.75

    closed_frame_counter = 0
    MILD_THRESHOLD = 15
    ALARM_THRESHOLD = 30
    MAR_YAWN_THRESHOLD = 0.6

    last_logged_status = None

    while True:
        success, frame = cap.read()
        if not success:
            time.sleep(0.05)
            continue

        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        new_status = "no_face"
        avg_ear, mar = 0.0, 0.0

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            mar = mouth_aspect_ratio(landmarks, MOUTH, w, h)

            if not calibrated:
                elapsed = time.time() - calib_start
                calib_ear_values.append(avg_ear)
                new_status = "calibrating"
                if elapsed >= CALIBRATION_SECONDS and calib_ear_values:
                    normal_ear = float(np.mean(calib_ear_values))
                    calibrated = True
            else:
                closed_threshold = normal_ear * EAR_DROP_RATIO
                if avg_ear < closed_threshold:
                    closed_frame_counter += 1
                else:
                    closed_frame_counter = 0

                if closed_frame_counter >= ALARM_THRESHOLD:
                    new_status = "alarm"
                elif closed_frame_counter >= MILD_THRESHOLD:
                    new_status = "mild_warning"
                elif mar > MAR_YAWN_THRESHOLD:
                    new_status = "yawn"
                else:
                    new_status = "normal"

        with state_lock:
            shared_state["status"] = new_status
            shared_state["ear"] = round(float(avg_ear), 3)
            shared_state["mar"] = round(float(mar), 3)
            shared_state["baseline_ear"] = round(float(normal_ear), 3)

            if new_status in ("alarm", "mild_warning", "yawn") and new_status != last_logged_status:
                shared_state["alert_count"] += 1
                shared_state["session_log"].append({
                    "time": time.strftime("%H:%M:%S"),
                    "status": new_status,
                })
                if new_status == "mild_warning":
                    threading.Thread(target=lambda: winsound.Beep(700, 200), daemon=True).start()
                elif new_status == "alarm":
                  threading.Thread(target=lambda: winsound.Beep(1200, 500), daemon=True).start()
        last_logged_status = new_status

        time.sleep(0.03)


app = Flask(__name__)
CORS(app)


@app.route("/status")
def status():
    with state_lock:
        return jsonify(shared_state)


if __name__ == "__main__":
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=5000, debug=False)