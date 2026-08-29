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
# SERIAL CONNECTION TO ARDUINO
# ============================================================

ARDUINO_PORT = "COM3"
BAUD_RATE = 9600

try:
    arduino = serial.Serial(
        ARDUINO_PORT,
        BAUD_RATE,
        timeout=1
    )

    time.sleep(2)

    print("Arduino connected on", ARDUINO_PORT)

except Exception as e:

    arduino = None

    print("WARNING: Arduino not connected.")
    print("Error:", e)


# ============================================================
# SHARED STATE
# ============================================================

state_lock = threading.Lock()

shared_state = {

    "status": "starting",

    "display_status": "STARTING",

    "ear": 0.0,

    "mar": 0.0,

    "baseline_ear": 0.0,

    "alert_count": 0,

    "session_log": []

}


# ============================================================
# FACE LANDMARK POINTS
# ============================================================

LEFT_EYE = [
    362,
    385,
    387,
    263,
    373,
    380
]

RIGHT_EYE = [
    33,
    160,
    158,
    133,
    153,
    144
]

MOUTH = [
    61,
    291,
    39,
    181,
    0,
    17
]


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

def eye_aspect_ratio(
    landmarks,
    eye_points,
    w,
    h
):

    coords = [
        (
            landmarks[i].x * w,
            landmarks[i].y * h
        )
        for i in eye_points
    ]

    p1, p2, p3, p4, p5, p6 = coords

    vertical_1 = euclidean(p2, p6)

    vertical_2 = euclidean(p3, p5)

    horizontal = euclidean(p1, p4)

    ear = (
        vertical_1 + vertical_2
    ) / (
        2.0 * horizontal + 1e-6
    )

    return ear


# ============================================================
# MOUTH ASPECT RATIO
# ============================================================

def mouth_aspect_ratio(
    landmarks,
    mouth_points,
    w,
    h
):

    coords = [
        (
            landmarks[i].x * w,
            landmarks[i].y * h
        )
        for i in mouth_points
    ]

    left, right, top1, bottom1, top2, bottom2 = coords

    vertical_1 = euclidean(
        top1,
        bottom1
    )

    vertical_2 = euclidean(
        top2,
        bottom2
    )

    horizontal = euclidean(
        left,
        right
    )

    mar = (
        vertical_1 + vertical_2
    ) / (
        2.0 * horizontal + 1e-6
    )

    return mar


# ============================================================
# SEND COMMAND TO ARDUINO
# ============================================================

last_arduino_command = None


def send_to_arduino(command):

    global last_arduino_command

    # Don't repeatedly send exactly the same command
    if command == last_arduino_command:
        return

    last_arduino_command = command

    if arduino is None:

        print("Arduino:", command)

        return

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
# BUZZER FUNCTIONS
# ============================================================

last_warning_beep = 0


def warning_beep():

    global last_warning_beep

    current_time = time.time()

    # Prevent continuous beeping
    if current_time - last_warning_beep < 1.5:

        return

    last_warning_beep = current_time

    threading.Thread(
        target=lambda: winsound.Beep(
            700,
            250
        ),
        daemon=True
    ).start()


def alarm_beep():

    threading.Thread(
        target=lambda: winsound.Beep(
            1200,
            700
        ),
        daemon=True
    ).start()


# ============================================================
# UPDATE SHARED STATE
# ============================================================

def update_state(
    status,
    display_status,
    ear,
    mar,
    baseline
):

    with state_lock:

        shared_state["status"] = status

        shared_state["display_status"] = display_status

        shared_state["ear"] = round(
            float(ear),
            3
        )

        shared_state["mar"] = round(
            float(mar),
            3
        )

        shared_state["baseline_ear"] = round(
            float(baseline),
            3
        )


# ============================================================
# ADD ALERT TO SESSION LOG
# ============================================================

def log_alert(status):

    with state_lock:

        shared_state["alert_count"] += 1

        shared_state["session_log"].append({

            "time": time.strftime(
                "%H:%M:%S"
            ),

            "status": status

        })


# ============================================================
# DRAW STATUS ON CAMERA
# ============================================================

def draw_text(
    frame,
    text,
    position,
    size=0.8
):

    cv2.putText(

        frame,

        text,

        position,

        cv2.FONT_HERSHEY_SIMPLEX,

        size,

        (0, 255, 0),

        2,

        cv2.LINE_AA

    )


# ============================================================
# DETECTION LOOP
# ============================================================

def detection_loop():

    global last_arduino_command

    mp_face_mesh = mp.solutions.face_mesh

    face_mesh = mp_face_mesh.FaceMesh(

        max_num_faces=1,

        refine_landmarks=True,

        min_detection_confidence=0.5,

        min_tracking_confidence=0.5

    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("ERROR: Camera could not be opened.")

        return


    # ========================================================
    # SETTINGS
    # ========================================================

    CALIBRATION_SECONDS = 5

    # Used if calibration fails
    DEFAULT_NORMAL_EAR = 0.28

    # Eyes considered closed when EAR falls below
    # 75% of normal EAR
    EAR_DROP_RATIO = 0.75

    # Number of frames
    MILD_THRESHOLD = 15

    ALARM_THRESHOLD = 30

    # Yawning threshold
    MAR_YAWN_THRESHOLD = 0.60

    # ========================================================
    # CALIBRATION VARIABLES
    # ========================================================

    calibrated = False

    normal_ear = DEFAULT_NORMAL_EAR

    calib_ear_values = []

    calib_start = time.time()

    closed_frame_counter = 0

    previous_status = None

    pull_over_started = False


    # ========================================================
    # MAIN CAMERA LOOP
    # ========================================================

    while True:

        success, frame = cap.read()

        if not success:

            time.sleep(0.05)

            continue


        h, w = frame.shape[:2]


        # ----------------------------------------------------
        # MIRROR CAMERA
        # ----------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )


        # ----------------------------------------------------
        # CONVERT BGR TO RGB
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # MEDIAPIPE
        # ----------------------------------------------------

        results = face_mesh.process(
            rgb_frame
        )


        # ----------------------------------------------------
        # DEFAULT VALUES
        # ----------------------------------------------------

        new_status = "no_face"

        display_status = "NO FACE"

        avg_ear = 0.0

        mar = 0.0


        # ====================================================
        # FACE DETECTED
        # ====================================================

        if results.multi_face_landmarks:

            landmarks = (
                results
                .multi_face_landmarks[0]
                .landmark
            )


            # ------------------------------------------------
            # CALCULATE LEFT EAR
            # ------------------------------------------------

            left_ear = eye_aspect_ratio(

                landmarks,

                LEFT_EYE,

                w,

                h

            )


            # ------------------------------------------------
            # CALCULATE RIGHT EAR
            # ------------------------------------------------

            right_ear = eye_aspect_ratio(

                landmarks,

                RIGHT_EYE,

                w,

                h

            )


            # ------------------------------------------------
            # AVERAGE EAR
            # ------------------------------------------------

            avg_ear = (
                left_ear + right_ear
            ) / 2.0


            # ------------------------------------------------
            # CALCULATE MAR
            # ------------------------------------------------

            mar = mouth_aspect_ratio(

                landmarks,

                MOUTH,

                w,

                h

            )


            # =================================================
            # CALIBRATION
            # =================================================

            if not calibrated:

                elapsed = (
                    time.time()
                    - calib_start
                )

                calib_ear_values.append(
                    avg_ear
                )

                new_status = "calibrating"

                display_status = (
                    "CALIBRATING - LOOK STRAIGHT"
                )


                # ---------------------------------------------
                # FINISH CALIBRATION
                # ---------------------------------------------

                if (

                    elapsed >= CALIBRATION_SECONDS

                    and len(calib_ear_values) > 10

                ):

                    normal_ear = float(
                        np.median(
                            calib_ear_values
                        )
                    )


                    # Safety check
                    if normal_ear < 0.10:

                        normal_ear = (
                            DEFAULT_NORMAL_EAR
                        )


                    calibrated = True


                    closed_frame_counter = 0


                    pull_over_started = False


                    last_arduino_command = None


                    send_to_arduino(
                        "NORMAL"
                    )


                    print(
                        "Calibration complete."
                    )

                    print(
                        "Baseline EAR:",
                        round(
                            normal_ear,
                            3
                        )
                    )


            # =================================================
            # DROWSINESS DETECTION
            # =================================================

            else:

                closed_threshold = (
                    normal_ear
                    * EAR_DROP_RATIO
                )


                # ---------------------------------------------
                # CHECK EYES CLOSED
                # ---------------------------------------------

                if avg_ear < closed_threshold:

                    closed_frame_counter += 1

                else:

                    closed_frame_counter = 0


                # ---------------------------------------------
                # HIGH DROWSINESS
                # ---------------------------------------------

                if (
                    closed_frame_counter
                    >= ALARM_THRESHOLD
                ):

                    new_status = (
                        "high_drowsiness"
                    )

                    display_status = (
                        "HIGH DROWSINESS - ALARM!"
                    )


                # ---------------------------------------------
                # DROWSINESS
                # ---------------------------------------------

                elif (
                    closed_frame_counter
                    >= MILD_THRESHOLD
                ):

                    new_status = "drowsy"

                    display_status = (
                        "DROWSY - WARNING"
                    )


                # ---------------------------------------------
                # YAWNING
                # ---------------------------------------------

                elif (
                    mar
                    > MAR_YAWN_THRESHOLD
                ):

                    new_status = "yawn"

                    display_status = (
                        "YAWNING DETECTED"
                    )


                # ---------------------------------------------
                # NORMAL
                # ---------------------------------------------

                else:

                    new_status = "normal"

                    display_status = "NORMAL"


        # ====================================================
        # HARDWARE CONTROL
        # ====================================================

        if new_status == "high_drowsiness":

            # -----------------------------------------------
            # SEND PULL OVER ONLY ONCE
            # -----------------------------------------------

            if not pull_over_started:

                pull_over_started = True

                send_to_arduino(
                    "STOP"
                )

                alarm_beep()


        elif new_status == "drowsy":

            # -----------------------------------------------
            # WARNING
            # -----------------------------------------------

            if not pull_over_started:

                send_to_arduino(
                    "WARNING"
                )

                warning_beep()


        elif new_status == "yawn":

            # -----------------------------------------------
            # YAWN
            # -----------------------------------------------

            if not pull_over_started:

                send_to_arduino(
                    "WARNING"
                )

                warning_beep()


        elif new_status == "normal":

            # -----------------------------------------------
            # RESET SYSTEM
            # -----------------------------------------------

            if pull_over_started:

                print(
                    "Driver returned to normal."
                )

                pull_over_started = False

                last_arduino_command = None


            send_to_arduino(
                "NORMAL"
            )



        # ====================================================
        # LOG ALERTS
        # ====================================================

        if new_status in (

            "drowsy",

            "high_drowsiness",

            "yawn"

        ):

            if new_status != previous_status:

                log_alert(
                    new_status
                )


        previous_status = new_status


        # ====================================================
        # UPDATE WEB DASHBOARD STATE
        # ====================================================

        update_state(

            new_status,

            display_status,

            avg_ear,

            mar,

            normal_ear

        )


        # ====================================================
        # CAMERA DISPLAY
        # ====================================================

        # Status
        draw_text(

            frame,

            "STATUS: " + display_status,

            (20, 40),

            0.75

        )


        # EAR
        draw_text(

            frame,

            f"EAR: {avg_ear:.3f}",

            (20, 80),

            0.65

        )


        # Baseline
        draw_text(

            frame,

            f"BASELINE EAR: {normal_ear:.3f}",

            (20, 115),

            0.65

        )


        # MAR
        draw_text(

            frame,

            f"MAR: {mar:.3f}",

            (20, 150),

            0.65

        )


        # Closed frame count
        draw_text(

            frame,

            f"EYE CLOSED FRAMES: {closed_frame_counter}",

            (20, 185),

            0.65

        )


        # Calibration message
        if not calibrated:

            elapsed = (
                time.time()
                - calib_start
            )

            remaining = max(
                0,
                CALIBRATION_SECONDS
                - elapsed
            )

            draw_text(

                frame,

                f"Calibration: {remaining:.1f}s",

                (20, 225),

                0.65

            )


        # ====================================================
        # SHOW CAMERA
        # ====================================================

        cv2.imshow(

            "Drowsiness Detection",

            frame

        )


        # ====================================================
        # KEYBOARD CONTROL
        # ====================================================

        key = cv2.waitKey(1) & 0xFF


        # Press Q to quit
        if key == ord("q"):

            break


    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()

    face_mesh.close()

    cv2.destroyAllWindows()

    if arduino is not None:

        try:

            arduino.close()

        except:

            pass


# ============================================================
# FLASK DASHBOARD
# ============================================================

app = Flask(__name__)

CORS(app)


# ============================================================
# STATUS API
# ============================================================

@app.route("/status")
def status():

    with state_lock:

        return jsonify(
            shared_state
        )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/")
def home():

    return jsonify({

        "system": "Drowsiness Detection",

        "status": "running",

        "message":
        "Drowsiness detection system is active."

    })


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print()
    print("======================================")
    print("     DROWSINESS DETECTION SYSTEM")
    print("======================================")
    print()
    print("Starting camera...")
    print("Arduino port:", ARDUINO_PORT)
    print("Dashboard: http://127.0.0.1:5000/status")
    print()
    print("Controls:")
    print("  Q = Quit")
    print()
    print("Look straight at the camera during")
    print("the 5-second calibration.")
    print()


    # --------------------------------------------------------
    # START DETECTION THREAD
    # --------------------------------------------------------

    detection_thread = threading.Thread(

        target=detection_loop,

        daemon=True

    )

    detection_thread.start()


    # --------------------------------------------------------
    # START FLASK SERVER
    # --------------------------------------------------------

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False

    )