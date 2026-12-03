# Signal-Body: Gesture Recognition for Isadora 4

Signal-Body is a Machine Learning (ML) toolset specifically designed for **Isadora 4**, leveraging the **Pythoner** actor to provide real-time time-series gesture classification. It allows performers and media artists to collect sensor data, train models, and recognize complex body movements directly within the Isadora environment.

## 🚀 Key Features

-   **Time-Series Classification**: Recognizes gestures over time, not just static poses.
-   **Multiple Modalities**: Support for Kinect (32 joints), IMUs (acceleration/gyro), force sensors, or any numeric data.
-   **Automated Feature Engineering**: Built-in calculation of velocity, acceleration, 3D magnitudes, and quaternion angular velocity.
-   **Dynamic Windowing**: Supports multiple overlapping window sizes to detect gestures of different durations (e.g., a quick "hit" vs. a slow "rotation").
-   **JSON-Based Pipeline**: Flexible data format that integrates easily with Isadora's data processing actors.
-   **Random Forest Backend**: Uses `scikit-learn` to provide robust classification with confidence scores.

## 📂 Project Structure

-   `ML-PIPO_vXX.izz`: Example Isadora files demonstrating the training and inference workflows.
-   `python_modules/`:
    -   `py_gesture_collector_trainer.py`: Handles data recording, sample management, and model training.
    -   `py_gesture_classification_system.py`: Performs real-time inference and prediction smoothing.
    -   `py_gesture_data_model.py`: Core logic for resampling, normalization, and feature extraction.
-   `_multifest/data/`: Default directory for stored gestures, models, and cache.

## 🛠️ Setup & Requirements

1.  **Isadora 4.x** with the **Pythoner** actor.
2.  **Python 3.9+** installed on your system.
3.  **Virtual Environment**:
    -   It is highly recommended to use a virtual environment.
    -   Install dependencies: `pip install -r requirements.txt`
    -   Key libraries: `numpy`, `scipy`, `scikit-learn`, `joblib`.

## 📖 How to Use

### 1. Data Collection
Use the `py_gesture_collector_trainer.py` script within a Pythoner actor:
-   **Start**: Trigger `start_trigger` to begin a new recording buffer.
-   **Record**: Send JSON samples (X, Y, Z, etc.) while `record_trigger` is active.
-   **Stop**: Set a `gesture_label` (e.g., "swipe_left") and trigger `stop_trigger`.
-   **Tip**: Collect at least 10-15 examples per gesture for better accuracy.

### 2. Training
-   Once you have enough samples, pulse the `train_now_trigger`.
-   The system will automatically resample all gestures to a canonical length (default 180 frames), calculate features, and save a `.joblib` model.

### 3. Real-time Classification
Use the `py_gesture_classification_system.py` script:
-   Stream the same JSON sample format into the actor.
-   The actor maintains a rolling buffer and outputs a JSON result containing the predicted `label`, `confidence`, and `motion_level`.
-   **Smoothing**: Built-in prediction history helps prevent "flickering" between classifications.

## 📊 Data Format

The system expects a JSON sample for every frame:
```json
{
  "time_ms": 1250,
  "channels": {
    "hand.x": 0.45,
    "hand.y": -0.12,
    "hand.z": 0.88
  }
}
```

## 📜 Documentation

For more detailed technical information, see:
-   [Gesture Recognition System Guide](gesture_recognition_system_isadora.md)
-   [Technical Overview](gesture_ml_overview.txt)

---
*Created for use with Troikatronix Isadora.*
