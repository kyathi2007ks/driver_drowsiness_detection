import cv2
import mediapipe as mp
import numpy as np
import time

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

def main():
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

    while True:
        success, frame = cap.read()
        if not success:
            break

        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        status_text = "No face detected"
        status_color = (200, 200, 200)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            mar = mouth_aspect_ratio(landmarks, MOUTH, w, h)

            if not calibrated:
                elapsed = time.time() - calib_start
                calib_ear_values.append(avg_ear)
                status_text = f"Calibrating... look straight ({int(CALIBRATION_SECONDS - elapsed)}s)"
                status_color = (255, 255, 0)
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
                    status_text = "DROWSY - ALARM!"
                    status_color = (0, 0, 255)
                elif closed_frame_counter >= MILD_THRESHOLD:
                    status_text = "Mild drowsiness warning"
                    status_color = (0, 255, 255)
                elif mar > MAR_YAWN_THRESHOLD:
                    status_text = "Yawn detected"
                    status_color = (0, 165, 255)
                else:
                    status_text = "Alert / Normal"
                    status_color = (0, 255, 0)

                cv2.putText(frame, f"EAR: {avg_ear:.2f} (baseline {normal_ear:.2f})",
                            (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(frame, f"MAR: {mar:.2f}",
                            (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.imshow("Driver Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()