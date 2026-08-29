import winsound
import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import serial

from flask import Flask, jsonify
from flask_cors import CORS


# ============================================================
# SERIAL CONNECTION
# ============================================================

# Arduino must be connected to COM4
arduino = serial.Serial("COM4", 9600, timeout=1)
time.sleep(2)

# Give Arduino time to reset after serial connection
time.sleep(2)


# ============================================================
# SHARED STATE
# ============================================================

state_lock = threading.Lock()

shared_state = {
    "status": "starting",
    "ear": 0.0,
    "mar": 0.0,
    "baseline_ear": 0.0,
    "alert_count": 0,
    "session_log": [],
}


# ============================================================
# MEDIAPIPE LANDMARK POINTS
# ============================================================

LEFT_EYE = [362, 385, 387, 263, 373, 380]

RIGHT_EYE = [33, 160, 158, 133, 153, 144]

MOUTH = [61, 291, 39, 181, 0, 17]


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def euclidean(p1, p2):

    return np.linalg.norm(
        np.array(p1) - np.array(p2)
    )


# ============================================================
# EYE ASPECT RATIO
# ============================================================

def eye_aspect_ratio(landmarks, eye_points, w, h):

    coords = [
        (landmarks[i].x * w,
         landmarks[i].y * h)
        for i in eye_points
    ]

    p1, p2, p3, p4, p5, p6 = coords

    ear = (
        euclidean(p2, p6) +
        euclidean(p3, p5)
    ) / (
        2.0 * euclidean(p1, p4) + 1e-6
    )

    return ear


# ============================================================
# MOUTH ASPECT RATIO
# ============================================================

def mouth_aspect_ratio(landmarks, mouth_points, w, h):

    coords = [
        (landmarks[i].x * w,
         landmarks[i].y * h)
        for i in mouth_points
    ]

    left, right, top1, bottom1, top2, bottom2 = coords

    mar = (
        euclidean(top1, bottom1) +
        euclidean(top2, bottom2)
    ) / (
        2.0 * euclidean(left, right) + 1e-6
    )

    return mar


# ============================================================
# SEND COMMAND TO ARDUINO
# ============================================================

def send_to_arduino(command):

    try:

        arduino.write(
            (command + "\n").encode()
        )

        print("Arduino:", command)

    except Exception as e:

        print(
            "Arduino communication error:",
            e
        )


# ============================================================
# DETECTION LOOP
# ============================================================

def detection_loop():

    mp_face_mesh = mp.solutions.face_mesh

    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Open laptop camera
    cap = cv2.VideoCapture(0)

    # ========================================================
    # CALIBRATION
    # ========================================================

    CALIBRATION_SECONDS = 5

    calib_start = time.time()

    calib_ear_values = []

    calibrated = False

    # Default EAR if calibration fails
    normal_ear = 0.28

    # ========================================================
    # DROWSINESS SETTINGS
    # ========================================================

    EAR_DROP_RATIO = 0.75

    closed_frame_counter = 0

    # Mild drowsiness
    MILD_THRESHOLD = 15

    # High drowsiness
    ALARM_THRESHOLD = 30

    # Yawning threshold
    MAR_YAWN_THRESHOLD = 0.6

    # ========================================================
    # STATUS TRACKING
    # ========================================================

    last_logged_status = None

    # Used so STOP is not repeatedly sent
    pull_over_started = False

    # Used so warning beep is not continuously triggered
    last_warning_time = 0

    WARNING_BEEP_INTERVAL = 2


    # ========================================================
    # MAIN LOOP
    # ========================================================

    while True:

        success, frame = cap.read()

        if not success:

            time.sleep(0.05)

            continue


        # ----------------------------------------------------
        # FRAME SIZE
        # ----------------------------------------------------

        h, w = frame.shape[:2]


        # ----------------------------------------------------
        # CONVERT BGR → RGB
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # MEDIAPIPE FACE PROCESSING
        # ----------------------------------------------------

        results = face_mesh.process(
            rgb_frame
        )


        # Default status
        new_status = "no_face"

        avg_ear = 0.0

        mar = 0.0


        # ====================================================
        # FACE DETECTED
        # ====================================================

        if results.multi_face_landmarks:

            landmarks = (
                results.multi_face_landmarks[0].landmark
            )


            # ------------------------------------------------
            # LEFT EYE
            # ------------------------------------------------

            left_ear = eye_aspect_ratio(
                landmarks,
                LEFT_EYE,1)