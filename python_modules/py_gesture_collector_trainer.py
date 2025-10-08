# py_gesture_collector_trainer.py
import os
import json
import numpy as np
import joblib
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Import the data model
from py_gesture_data_model import GestureDataModel

# --- Safe project-level base directory detection ---
# Go one level up from the folder containing this script
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Define a safe writable project data path (in _multifest/data relative to script)
DATA_DIR = os.path.join(BASE_DIR, "_multifest", "data")

# Make sure the data folder exists
os.makedirs(DATA_DIR, exist_ok=True)

# Global variables need to be defined before they're referenced
data_model = None
current_buffer = None
data_dir = "./data"  # This needs to be defined before python_init uses it
RANDOM_STATE = 42

"""
GESTURE COLLECTOR AND TRAINER SYSTEM
====================================

This script provides a complete system for collecting gesture data and training machine learning models
to recognize these gestures. It's designed to work with the Pythoner actor in Isadora.

INPUT PARAMETERS:
----------------

1. model_name: String (default: "rf_gesture_model")
   - The name to use when saving the trained model file
   - Example: "dance_gestures_model" or "conductor_gestures_model"
   - This names the output .joblib file that will be created during training
   - Multiple models can be created for different purposes or sensor configurations

2. json_sample: String (JSON format)
   - The current sensor data in JSON format
   - Must contain "channels" object with sensor values and "time_ms" field
   - Example: {"time_ms": 0, "channels": {"imu/acc.x": -0.01, "imu/acc.y": 0.02}, "meta": {"source": "pipo"}}
   - Each sample represents one frame/time step of sensor data

3. gesture_label: String
   - The class label for the gesture being recorded
   - Used to categorize and save the current buffer when stop_trigger is activated
   - Example: "wave_right", "thrust", "pirouette"
   - Each unique gesture_label becomes a class that the model can recognize

4. window_size: Integer (optional)
   - Number of samples to include in a gesture window
   - Default is the actual number of samples collected between start and stop triggers
   - When specified, this provides several benefits:
     a) Standardization: Ensures all gesture examples have the same length
     b) Trimming: Can truncate extra samples if recording was too long
     c) Consistency: Helps when comparing gestures of different durations
     d) Classification: During runtime, fixed window sizes help with sliding window detection
   - Example: 180 (for a 6-second gesture at 30Hz)
   - Smaller values (e.g., 90) for quick gestures, larger values (e.g., 300) for complex gestures
   - This value affects how gestures are processed during both training and classification

5. data_dir: String (default: "./data")
   - Directory for storing gesture data and trained models
   - Example: "./my_gesture_project/data"
   - Creates subdirectories: gestures/, models/, cache/

6. start_trigger: Boolean
   - Initialize a new buffer for recording a gesture
   - Set to True to begin collecting a new gesture sequence
   - Clears any previous recording buffer

7. record_trigger: Boolean
   - Add the current JSON sample to the buffer
   - Set to True each time a new sample should be added to the current gesture
   - Typically activated repeatedly while capturing a gesture

8. stop_trigger: Boolean
   - Save the current buffer as a complete gesture example
   - Set to True when a gesture recording is complete
   - Requires gesture_label to be set to save the gesture

9. train_now_trigger: Boolean
   - Trigger the training process on all collected examples
   - Set to True to train and save a machine learning model
   - Uses model_name parameter for the output file name

WORKFLOW:
--------
1. Set start_trigger to True to initialize recording buffer
2. Repeatedly send json_samples with record_trigger set to True
3. When the gesture is complete, set gesture_label and stop_trigger to True
4. Repeat steps 1-3 to collect multiple examples of different gestures
5. Set train_now_trigger to True to train and save the model

OUTPUT:
------
- status_message: String
  - Returns the current status of the system
  - Examples: "New buffer initialized", "Sample added to buffer. Buffer size: 10",
    "Gesture 'wave_right' saved to /data/gestures/wave_right/2025-10-01T12-34-56Z.json",
    "Training complete. Model saved to /data/models/my_model.joblib. Accuracy: 0.95, Gestures: 50, Classes: 5"
"""

# Add state management
STATE_STOPPED = "STOPPED"
STATE_STARTED = "STARTED"
STATE_RECORDING = "RECORDING"
current_state = STATE_STOPPED


# iz_input 1 "model_name"
# iz_input 2 "json_sample"
# iz_input 3 "gesture_label"
# iz_input 4 "window_size"
# iz_input 5 "data_dir"
# iz_input 6 "start_trigger"
# iz_input 7 "record_trigger"
# iz_input 8 "stop_trigger"
# iz_input 9 "train_now_trigger"
# iz_output 1 "status_message"
# iz_output 2 "current_state"

def python_init(model_name, json_sample, gesture_label, window_size,
                data_dir_input, start_trigger, record_trigger, stop_trigger,
                train_now_trigger):
    """
    Initialize the collector/trainer.
    Called once when the actor is created.
    """
    global data_model, current_buffer, data_dir, current_state

    # Set the data directory if provided, otherwise use default
    if data_dir_input:
        data_dir = data_dir_input

    # Initialize the data model
    data_model = GestureDataModel(data_dir=DATA_DIR)
    current_buffer = data_model.init_buffer()
    current_state = STATE_STOPPED

    return ["Gesture collector/trainer initialized", current_state]


def analyze_sample_timing(buffer):
    """
    Analyzes timing consistency between samples in the buffer.

    Args:
        buffer: List of sample dictionaries

    Returns:
        Dictionary with timing statistics
    """
    if not buffer or len(buffer) < 2:
        return {"status": "Too few samples for timing analysis"}

    # Extract time_ms values from each sample
    times = []
    for sample in buffer:
        if "time_ms" in sample:
            times.append(sample["time_ms"])

    if not times or len(times) < 2:
        return {"status": "No time_ms data available in samples"}

    # Calculate time differences between consecutive samples
    time_diffs = [times[i + 1] - times[i] for i in range(len(times) - 1)]

    # Calculate statistics
    avg_diff = sum(time_diffs) / len(time_diffs)
    min_diff = min(time_diffs)
    max_diff = max(time_diffs)

    # Standard deviation
    variance = sum((x - avg_diff) ** 2 for x in time_diffs) / len(time_diffs)
    std_dev = variance ** 0.5

    # Find large deviations (more than 2x the average difference)
    threshold = avg_diff * 2
    large_deviations = [(i, time_diffs[i]) for i in range(len(time_diffs)) if time_diffs[i] > threshold]

    # Check for consistency (low standard deviation relative to average)
    consistency_ratio = std_dev / avg_diff if avg_diff > 0 else float('inf')
    timing_status = "Good" if consistency_ratio < 0.2 else "Warning" if consistency_ratio < 0.5 else "Poor"

    # Expected sample rate based on time differences
    if avg_diff > 0:
        estimated_sample_rate = 1000 / avg_diff  # Convert ms to Hz
    else:
        estimated_sample_rate = 0

    # Sample duration in seconds
    if len(times) >= 2:
        duration_sec = (times[-1] - times[0]) / 1000.0
    else:
        duration_sec = 0

    return {
        "status": timing_status,
        "sample_count": len(times),
        "duration_sec": duration_sec,
        "avg_interval_ms": avg_diff,
        "min_interval_ms": min_diff,
        "max_interval_ms": max_diff,
        "std_dev_ms": std_dev,
        "estimated_sample_rate_hz": estimated_sample_rate,
        "large_gaps": large_deviations if large_deviations else "None detected",
        "consistency_ratio": consistency_ratio
    }


def save_and_process_gesture(label, window_size=None):
    """
    Save the current buffer as a gesture and clear the buffer.

    Args:
        label: Gesture class label
        window_size: Window size in samples (optional)

    Returns:
        Status message
    """
    global current_buffer, data_model, current_state

    if not current_buffer:
        return "Error: Buffer is empty, nothing to save"

    try:
        # Analyze sample timing before saving
        timing_stats = analyze_sample_timing(current_buffer)

        # Get original buffer size for comparison
        original_sample_count = len(current_buffer)

        # Calculate any trimming that will happen
        trimming_info = ""
        if window_size and window_size < original_sample_count:
            trimming_info = f" (trimmed from {original_sample_count} samples)"

        # Save the gesture
        file_path = data_model.save_gesture(current_buffer, label, window_size)

        # Print detailed statistics about the recording
        print("\n===== GESTURE RECORDING STATISTICS =====")
        print(f"Gesture Label: {label}")
        print(f"Samples Recorded: {original_sample_count}")

        if window_size:
            print(f"Window Size Specified: {window_size}{trimming_info}")

        print(f"\nTiming Analysis:")
        print(f"- Duration: {timing_stats['duration_sec']:.2f} seconds")
        print(f"- Sample Rate: {timing_stats['estimated_sample_rate_hz']:.2f} Hz")
        print(f"- Average Interval: {timing_stats['avg_interval_ms']:.2f} ms")
        print(f"- Timing Consistency: {timing_stats['status']}")

        if timing_stats['status'] != "Good":
            print(f"- Minimum Interval: {timing_stats['min_interval_ms']:.2f} ms")
            print(f"- Maximum Interval: {timing_stats['max_interval_ms']:.2f} ms")
            print(f"- Standard Deviation: {timing_stats['std_dev_ms']:.2f} ms")

            if timing_stats['large_gaps'] != "None detected":
                print(f"- Large Gaps Detected: {len(timing_stats['large_gaps'])} instances")
                for idx, gap in timing_stats['large_gaps'][:3]:  # Show first 3 gaps
                    print(f"  * Gap of {gap:.2f} ms after sample #{idx + 1}")
                if len(timing_stats['large_gaps']) > 3:
                    print(f"  * ... and {len(timing_stats['large_gaps']) - 3} more gaps")

        print(f"\nSaved to: {file_path}")
        print("=========================================\n")

        # Reset buffer
        current_buffer = data_model.init_buffer()

        # Update state
        current_state = STATE_STOPPED

        # Create a concise status message for Isadora
        status_message = (
            f"Gesture '{label}' saved: {original_sample_count} samples"
            f"{trimming_info} ({timing_stats['duration_sec']:.2f}s, "
            f"~{timing_stats['estimated_sample_rate_hz']:.1f} Hz, "
            f"timing: {timing_stats['status']})"
        )

        return status_message
    except Exception as e:
        # Reset state to STOPPED in case of error
        current_state = STATE_STOPPED
        return f"Error saving gesture: {str(e)}"


# def train_model(model_name="rf_gesture_model"):
#     """
#     Train a model using all collected gestures.
#
#     Returns:
#         Status message with training results
#     """
#     global data_model
#
#     try:
#         # Load all gestures
#         all_gestures = data_model.load_all_gestures()
#
#         if not all_gestures:
#             return "Error: No gestures found for training"
#
#         # Preprocess gestures into feature vectors
#         X = []
#         y = []
#
#         for gesture in all_gestures:
#             label = gesture.get("label")
#             sequence = gesture.get("sequence", [])
#
#             # Process sequence into feature vector
#             try:
#                 feature_vector = data_model.preprocess_sequence(sequence)
#                 X.append(feature_vector)
#                 y.append(label)
#             except Exception as e:
#                 print(f"Error processing gesture {label}: {e}")
#
#         if not X:
#             return "Error: Failed to process any gestures"
#
#         # Split into training and test sets
#         X_train, X_test, y_train, y_test = train_test_split(
#             X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
#         )
#
#         # Train RandomForestClassifier
#         model = RandomForestClassifier(
#             n_estimators=300,
#             max_depth=None,
#             class_weight="balanced",
#             random_state=RANDOM_STATE
#         )
#
#         model.fit(X_train, y_train)
#
#         # Evaluate on test set
#         y_pred = model.predict(X_test)
#         report = classification_report(y_test, y_pred, output_dict=True)
#
#         # Save model
#         if not os.path.exists(data_model.models_dir):
#             os.makedirs(data_model.models_dir)
#
#         model_path = os.path.join(data_model.models_dir, f"{model_name}.joblib")
#         joblib.dump(model, model_path)
#
#         # Create summary of results
#         accuracy = report['accuracy']
#         n_gestures = len(all_gestures)
#         n_classes = len(set(y))
#
#         return (f"Training complete. Model saved to {model_path}. "
#                 f"Accuracy: {accuracy:.2f}, Gestures: {n_gestures}, Classes: {n_classes}")
#
#     except Exception as e:
#         return f"Error during training: {str(e)}"


# def train_model(model_name="rf_gesture_model"):
#     """
#     Train a model using all collected gesture samples (JSON files only).
#     Skips malformed, background, or unlabeled samples automatically.
#     """
#     global data_model
#
#     try:
#         all_gestures = data_model.load_all_gestures()
#         valid_gestures = []
#
#         for g in all_gestures:
#             if not isinstance(g, dict):
#                 continue
#
#             label = g.get("label")
#             window_size = g.get("window_size")
#
#             # Skip any file without a label or window_size
#             if not label or window_size is None:
#                 continue
#
#             # # Merge the 2 background types into one Classification
#             # if "background" in label.lower():
#             #     label = "background"
#
#             valid_gestures.append(g)
#
#         if not valid_gestures:
#             return "Error: No valid gestures found for training"
#
#         X, y = [], []
#
#         for gesture in valid_gestures:
#             label = gesture["label"]
#             sequence = gesture.get("sequence", [])
#             try:
#                 feature_vector = data_model.preprocess_sequence(sequence)
#                 X.append(feature_vector)
#                 y.append(label)
#             except Exception as e:
#                 print(f"Error processing gesture '{label}': {e}")
#
#         if not X:
#             return "Error: Failed to process any valid gestures"
#
#         # Train-test split
#         X_train, X_test, y_train, y_test = train_test_split(
#             X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
#         )
#
#         model = RandomForestClassifier(
#             n_estimators=300,
#             max_depth=None,
#             class_weight="balanced",
#             random_state=RANDOM_STATE
#         )
#         model.fit(X_train, y_train)
#
#         y_pred = model.predict(X_test)
#         report = classification_report(y_test, y_pred, output_dict=True)
#
#         # Save model
#         os.makedirs(data_model.models_dir, exist_ok=True)
#         model_path = os.path.join(data_model.models_dir, f"{model_name}.joblib")
#         joblib.dump(model, model_path)
#
#         accuracy = report["accuracy"]
#         n_gestures = len(valid_gestures)
#         n_classes = len(set(y))
#
#         return (f"Training complete. Model saved to {model_path}. "
#                 f"Accuracy: {accuracy:.2f}, Gestures: {n_gestures}, Classes: {n_classes}")
#
#     except Exception as e:
#         return f"Error during training: {str(e)}"

def train_model(model_name="rf_gesture_model"):
    """
    Train a model using all collected gesture samples (JSON files only).
    Handles small or unbalanced datasets gracefully and logs class distributions.
    """
    global data_model

    try:
        all_gestures = data_model.load_all_gestures()
        valid_gestures = []

        for g in all_gestures:
            if not isinstance(g, dict):
                continue

            label = g.get("label")
            window_size = g.get("window_size")

            # Skip any malformed or unlabeled data
            if not label or window_size is None:
                continue

            # Optionally merge background labels
            if "background" in label.lower():
                label = "background"
                g["label"] = label

            valid_gestures.append(g)

        if not valid_gestures:
            return "Error: No valid gestures found for training"

        X, y = [], []

        for gesture in valid_gestures:
            label = gesture["label"]
            sequence = gesture.get("sequence", [])
            try:
                feature_vector = data_model.preprocess_sequence(sequence)
                X.append(feature_vector)
                y.append(label)
            except Exception as e:
                print(f"Error processing gesture '{label}': {e}")

        if not X:
            return "Error: Failed to process any valid gestures"

        # Handle small datasets safely
        class_counts = {cls: y.count(cls) for cls in set(y)}
        if len(set(y)) > 1 and all(count > 3 for count in class_counts.values()):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
            )
        else:
            print("[Warning] Dataset too small for stratified split. Using all samples for training.")
            X_train, X_test, y_train, y_test = X, X, y, y

        # Train Random Forest
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)

        # Evaluate with zero_division=0 to avoid warnings
        y_pred = model.predict(X_test)
        from collections import Counter
        print("Training set class counts:", Counter(y_train))
        print("Test set class counts:", Counter(y_test))
        print("Predicted counts:", Counter(y_pred))

        report = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )

        # Save model
        os.makedirs(data_model.models_dir, exist_ok=True)
        model_path = os.path.join(data_model.models_dir, f"{model_name}.joblib")
        joblib.dump(model, model_path)

        accuracy = report.get("accuracy", 0.0)
        n_gestures = len(valid_gestures)
        n_classes = len(set(y))

        return (f"Training complete. Model saved to {model_path}. "
                f"Accuracy: {accuracy:.2f}, Gestures: {n_gestures}, Classes: {n_classes}")

    except Exception as e:
        return f"Error during training: {str(e)}"


def python_main(model_name, json_sample, gesture_label, window_size,
                data_dir_input, start_trigger, record_trigger, stop_trigger,
                train_now_trigger):
    """
    Main function called by Pythoner for gesture collection and training.

    Returns:
        [status_message, current_state]
    """
    global data_model, current_buffer, data_dir, current_state

    status_message = "Waiting for trigger..."

    # Update data directory if changed
    if data_dir_input and data_dir_input != data_dir:
        data_dir = data_dir_input
        data_model = GestureDataModel(data_dir=DATA_DIR)
        status_message = f"Data directory updated to {data_dir}"

    # Handle triggers based on current state
    if start_trigger:
        current_buffer = data_model.init_buffer()
        current_state = STATE_STARTED
        status_message = "New buffer initialized, ready to record"

    elif record_trigger and json_sample:
        # Check if we're in a valid state to record
        if current_state == STATE_STARTED or current_state == STATE_RECORDING:
            try:
                current_buffer = data_model.add_to_buffer(current_buffer, json_sample)
                buffer_size = len(current_buffer)
                current_state = STATE_RECORDING
                status_message = f"Sample added to buffer. Buffer size: {buffer_size}"
            except Exception as e:
                status_message = f"Error adding sample: {str(e)}"
        else:
            status_message = "Error: Must call start_trigger before record_trigger"

    elif stop_trigger and gesture_label:
        # Check if we're in a valid state to stop
        if current_state == STATE_RECORDING or current_state == STATE_STARTED:
            status_message = save_and_process_gesture(gesture_label, window_size)
            # State is updated to STOPPED inside save_and_process_gesture
        else:
            status_message = "Error: Nothing to save, must start and record first"

    elif train_now_trigger:
        # We can train regardless of state
        status_message = train_model(model_name)

    # Return both the status message and current state
    return [status_message, current_state]


def python_finalize():
    """
    Finalize function called by Pythoner before deactivation.
    """
    global current_buffer, current_state

    # Clear buffer and reset state
    current_buffer = None
    current_state = STATE_STOPPED

    return ["Gesture collector/trainer finalized", current_state]


if __name__ == '__main__':
    # Testing code for running outside Isadora
    status, state = python_init("default_model", "", "", None, "", False, False, False, False)
    print(f"Status: {status}, State: {state}")

    # Example sample in JSON format
    sample1 = json.dumps({
        "time_ms": 0,
        "channels": {
            "joints/hip.x": 0.12, "joints/hip.y": 1.05, "joints/hip.z": 2.33,
            "imu/ax": -0.02, "imu/ay": 0.10, "imu/az": 0.98,
            "force/grip": 0.21
        },
        "meta": {"source": "kinect_v2", "subject_id": "A01", "fps": 30}
    })

    sample2 = json.dumps({
        "time_ms": 33,
        "channels": {
            "joints/hip.x": 0.14, "joints/hip.y": 1.08, "joints/hip.z": 2.35,
            "imu/ax": -0.04, "imu/ay": 0.12, "imu/az": 0.97,
            "force/grip": 0.22
        },
        "meta": {"source": "kinect_v2", "subject_id": "A01", "fps": 30}
    })

    # Test collector functions - updated to match new parameter order

    # Try to record without starting first (should fail)
    status, state = python_main("default_model", sample1, "", None, "", False, True, False, False)
    print(f"Status: {status}, State: {state}")

    # Start properly
    status, state = python_main("default_model", "", "", None, "./test_data", True, False, False, False)
    print(f"Status: {status}, State: {state}")

    # Record samples
    status, state = python_main("default_model", sample1, "", None, "", False, True, False, False)
    print(f"Status: {status}, State: {state}")
    status, state = python_main("default_model", sample2, "", None, "", False, True, False, False)
    print(f"Status: {status}, State: {state}")

    # Stop and save
    status, state = python_main("default_model", "", "wave_right", 180, "", False, False, True, False)
    print(f"Status: {status}, State: {state}")

    # Try to stop again (should fail gracefully)
    status, state = python_main("default_model", "", "wave_right", 180, "", False, False, True, False)
    print(f"Status: {status}, State: {state}")

    # Clean up
    status, state = python_finalize()
    print(f"Status: {status}, State: {state}")
