
import os
import csv
import joblib
from datetime import datetime
from flask import Flask, request, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(
    BASE_DIR, "models", "focusvision_model.joblib"
)

log_path = os.path.join(
    BASE_DIR, "data", "session_logs.csv"
)

saved_data = joblib.load(model_path)
model = saved_data["model"]
features = saved_data["features"]

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>FocusVision Dashboard</title>
    <style>
        body {
            font-family: Arial;
            background: #f0f2f5;
            padding: 30px;
        }
        .container {
            background: white;
            padding: 25px;
            max-width: 750px;
            margin: auto;
            border-radius: 10px;
        }
        input {
            padding: 9px;
            margin: 8px;
            width: 180px;
        }
        button {
            padding: 10px 20px;
            background: #2563eb;
            color: white;
            border: none;
            cursor: pointer;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }
        th, td {
            border: 1px solid #ddd;
            padding: 9px;
            text-align: center;
        }
    </style>
</head>
<body>
<div class="container">
    <h1>FocusVision Dashboard</h1>
    <p>Behaviour Prediction and Session Report</p>

    <h3>Enter Behaviour Features</h3>

    <form method="POST">
        Eye Aspect Ratio:
        <input name="eye_aspect_ratio" type="number"
        step="any" value="0.30" required><br>

        Blink Rate:
        <input name="blink_rate" type="number"
        step="any" value="12" required><br>

        Gaze Deviation:
        <input name="gaze_deviation" type="number"
        step="any" value="0.05" required><br>

        Head Pose Yaw:
        <input name="head_pose_yaw" type="number"
        step="any" value="2" required><br>

        Head Pose Pitch:
        <input name="head_pose_pitch" type="number"
        step="any" value="3" required><br>

        <button type="submit">Predict Behaviour</button>
    </form>

    {% if prediction %}
        <h2>Predicted Behaviour: {{ prediction }}</h2>
    {% endif %}

    <h3>Session Monitoring and Report</h3>

    <p>Total predictions recorded: {{ total }}</p>

    <table>
        <tr>
            <th>Time</th>
            <th>Predicted Behaviour</th>
        </tr>
        {% for item in records %}
        <tr>
            <td>{{ item[0] }}</td>
            <td>{{ item[1] }}</td>
        </tr>
        {% endfor %}
    </table>

    <p><small>
    Demo using manually entered sample features and a model
    trained on synthetic data. This is not a measure of actual attention.
    </small></p>
</div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def dashboard():
    prediction = None

    if request.method == "POST":
        values = [
            float(request.form[feature])
            for feature in features
        ]

        prediction = model.predict([values])[0]

        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        with open(log_path, "a", newline="") as file:
            writer = csv.writer(file)

            if file.tell() == 0:
                writer.writerow(["Time", "Behaviour"])

            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                prediction
            ])

    records = []

    if os.path.exists(log_path):
        with open(log_path, "r", newline="") as file:
            reader = csv.reader(file)
            next(reader, None)
            records = list(reader)

    return render_template_string(
        HTML,
        prediction=prediction,
        records=records[-10:][::-1],
        total=len(records)
    )


if __name__ == "__main__":
    app.run(debug=True)
