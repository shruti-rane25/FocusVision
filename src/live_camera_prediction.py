import cv2
import mediapipe as mp
import numpy as np
import time
import os
import csv
from datetime import datetime


from prediction_engine import predict_behaviour
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(BASE_DIR, "data", "session_logs.csv")
def save_prediction(behaviour):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    file_exists = os.path.exists(LOG_PATH)

    with open(LOG_PATH, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists or os.path.getsize(LOG_PATH) == 0:
            writer.writerow(["Time", "Behaviour"])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            behaviour
        ])

def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def detect_and_predict():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not access webcam.")
        return

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    blink_count = 0
    eye_was_closed = False
    start_time = time.time()
    last_logged_behaviour = None

    print("FocusVision live prediction started.")
    print("Press q to stop.")

    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        behaviour = "No face detected"

        if results.multi_face_landmarks:

            face = results.multi_face_landmarks[0].landmark

            def point(index):
                return (face[index].x, face[index].y)

            # Calculate eye aspect ratio
            left_ear = (
                distance(point(160), point(144)) +
                distance(point(158), point(153))
            ) / (2 * distance(point(33), point(133)))

            right_ear = (
                distance(point(385), point(380)) +
                distance(point(387), point(373))
            ) / (2 * distance(point(362), point(263)))

            ear = (left_ear + right_ear) / 2

            # Detect blinks
            eyes_closed = ear < 0.20

            if eyes_closed and not eye_was_closed:
                blink_count += 1

            eye_was_closed = eyes_closed

            elapsed = max(time.time() - start_time, 1)
            blink_rate = min((blink_count / elapsed) * 60, 35)

            # Estimate gaze deviation using iris position
            left_iris = point(468)
            right_iris = point(473)

            left_center = (
                point(33)[0] + point(133)[0]
            ) / 2

            right_center = (
                point(362)[0] + point(263)[0]
            ) / 2

            left_width = distance(point(33), point(133))
            right_width = distance(point(362), point(263))

            left_gaze = abs(left_iris[0] - left_center) / max(left_width, 0.001)
            right_gaze = abs(right_iris[0] - right_center) / max(right_width, 0.001)

            gaze_deviation = (left_gaze + right_gaze) / 2

            # Approximate head orientation from facial landmarks
            eye_center = (point(33)[0] + point(263)[0]) / 2
            eye_width = distance(point(33), point(263))

            head_pose_yaw = (
                (point(1)[0] - eye_center) / max(eye_width, 0.001)
            ) * 90

            eye_y = (point(33)[1] + point(263)[1]) / 2
            mouth_y = point(152)[1]

            head_pose_pitch = (
                (point(1)[1] - eye_y) /
                max(abs(mouth_y - eye_y), 0.001) - 0.5
            ) * 40

            # Send features to trained model
            behaviour = predict_behaviour(
                eye_aspect_ratio=ear,
                blink_rate=blink_rate,
                gaze_deviation=gaze_deviation,
                head_pose_yaw=head_pose_yaw,
                head_pose_pitch=head_pose_pitch
            )

            if behaviour != last_logged_behaviour:
                save_prediction(behaviour)
                last_logged_behaviour = behaviour

            cv2.putText(
                frame,
                "Face Detected",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Behaviour: " + str(behaviour),
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "EAR: " + str(round(ear, 3)),
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Blink Count: " + str(blink_count),
                (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        else:
            eye_was_closed = False

            cv2.putText(
                frame,
                "No Face Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow("FocusVision - Live Prediction", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    face_mesh.close()
    cv2.destroyAllWindows()

    print("FocusVision stopped.")
    print("Total blinks:", blink_count)


if __name__ == "__main__":
    detect_and_predict()
