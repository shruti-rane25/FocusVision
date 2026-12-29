
import joblib
import pandas as pd

# Load the trained model
saved_data = joblib.load("models/focusvision_model.joblib")

model = saved_data["model"]
features = saved_data["features"]


def predict_behaviour(
    eye_aspect_ratio,
    blink_rate,
    gaze_deviation,
    head_pose_yaw,
    head_pose_pitch
):
    # Prepare input data
    input_data = pd.DataFrame(
        [[
            eye_aspect_ratio,
            blink_rate,
            gaze_deviation,
            head_pose_yaw,
            head_pose_pitch
        ]],
        columns=features
    )

    # Predict behaviour
    prediction = model.predict(input_data)[0]

    return prediction


if __name__ == "__main__":

    result = predict_behaviour(
        eye_aspect_ratio=0.30,
        blink_rate=12,
        gaze_deviation=0.05,
        head_pose_yaw=2,
        head_pose_pitch=3
    )

    print("FocusVision Behaviour Prediction:", result)
