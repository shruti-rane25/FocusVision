
import os
import numpy as np
import pandas as pd

np.random.seed(42)

samples = 200

# Looking forward
forward = pd.DataFrame({
    "eye_aspect_ratio": np.random.uniform(0.25, 0.38, samples),
    "blink_rate": np.random.uniform(8, 20, samples),
    "gaze_deviation": np.random.uniform(0, 0.15, samples),
    "head_pose_yaw": np.random.uniform(-10, 10, samples),
    "head_pose_pitch": np.random.uniform(-10, 10, samples),
    "behaviour": "looking_forward"
})

# Looking away
away = pd.DataFrame({
    "eye_aspect_ratio": np.random.uniform(0.20, 0.38, samples),
    "blink_rate": np.random.uniform(8, 25, samples),
    "gaze_deviation": np.random.uniform(0.20, 0.60, samples),
    "head_pose_yaw": np.random.uniform(-35, 35, samples),
    "head_pose_pitch": np.random.uniform(-15, 15, samples),
    "behaviour": "looking_away"
})

# Eyes closed
closed = pd.DataFrame({
    "eye_aspect_ratio": np.random.uniform(0.05, 0.18, samples),
    "blink_rate": np.random.uniform(15, 35, samples),
    "gaze_deviation": np.random.uniform(0, 0.15, samples),
    "head_pose_yaw": np.random.uniform(-10, 10, samples),
    "head_pose_pitch": np.random.uniform(-10, 10, samples),
    "behaviour": "eyes_closed"
})

# Combine and shuffle data
dataset = pd.concat([forward, away, closed], ignore_index=True)
dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

# Save dataset in the data folder
os.makedirs("data", exist_ok=True)
dataset.to_csv("data/focusvision_dataset.csv", index=False)

print("FocusVision dataset created successfully!")
print("Total records:", len(dataset))
print(dataset.head())
print("\nBehaviour distribution:")
print(dataset["behaviour"].value_counts())
