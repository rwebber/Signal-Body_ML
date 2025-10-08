# py_gesture_runtime_classifier.py — Enhanced Confidence & Stability
import os
import json
import numpy as np
import joblib
from collections import deque

# Import the data model
from py_gesture_data_model import GestureDataModel

# --- Safe project-level base directory detection ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "_multifest", "data")
os.makedirs(DATA_DIR, exist_ok=True)

# iz_input 1 "model_name"
# iz_input 2 "json_sample"
# iz_input 3 "classify_trigger"
# iz_input 4 "window_sizes"
# iz_input 5 "data_dir"
# iz_input 6 "threshold"
# iz_output 1 "classification_result"


# Globals
data_model = None
model = None
data_dir = "./data"
rolling_buffer = deque(maxlen=300)
window_sizes = [180]
confidence_threshold = 0.6
model_name = "rf_gesture_model"

# For smoothing predictions
prediction_history = deque(maxlen=5)  # last 5 predictions

# Cached config tracking
_last_model_name = None
_last_window_sizes_raw = None
_last_data_dir = None
_last_threshold = None


def python_init(model_name_input, json_sample, classify_trigger, window_sizes_input, data_dir_input, threshold_input):
    """
    Initializes the global model and configuration for gesture data processing.

    This function sets up the environment by initializing the gesture data model
    and loading the necessary resources based on the provided parameters. It also
    updates internal state variables to track the current configuration.

    Raises:
        Exception: If the model fails to load.

    Args:
        model_name_input (str): The name of the model to be used. If not provided,
            the default model name from the gesture data configuration is used.
        json_sample (str): Path or reference to the JSON sample, used as part of
            the initialization process.
        classify_trigger (bool): A flag indicating whether classification mode
            should be enabled during initialization.
        window_sizes_input (list[int]): A list of window sizes to be used for
            gesture data analysis during processing.
        data_dir_input (str): Path to the data directory. If not provided, the
            default data directory from the gesture data configuration is used.
        threshold_input (float): The confidence threshold for gesture
            classification.

    Returns:
        str: Status or message indicating the result of the model loading process.
    """
    global data_model, data_dir, model_name
    global _last_model_name, _last_window_sizes_raw, _last_data_dir, _last_threshold

    if data_dir_input:
        data_dir = data_dir_input
    data_model = GestureDataModel(data_dir=DATA_DIR)
    if model_name_input:
        model_name = model_name_input

    _last_model_name = model_name
    _last_data_dir = data_dir
    _last_threshold = confidence_threshold

    return load_model()


def load_model():
    """
    Load a machine learning model from a specified file path. The function constructs the path using
    the models directory and the model name, checks if the file exists, and then attempts to load
    the model using the joblib library. If the file does not exist, it returns an error message.
    If there is an error during loading, it returns the error details.

    Returns
    -------
    str
        A message indicating whether the model was successfully loaded,
        whether the model file was not found, or if there was an error
        during loading.
    """
    global model, data_model, model_name
    model_path = os.path.join(data_model.models_dir, f"{model_name}.joblib")
    if not os.path.exists(model_path):
        return f"Model not found at: {model_path}"
    try:
        model = joblib.load(model_path)
        return f"Model '{model_name}' loaded successfully"
    except Exception as e:
        return f"Error loading model: {str(e)}"


def signal_variance(window):
    """
    Computes the variance of signal values from a collection of samples.

    This function calculates the variance of signal channel values from a
    collection of samples provided in the input window. Each sample is
    expected to be a dictionary containing a "channels" entry, which itself is
    a dictionary of numerical values. If the input is empty or an error
    occurs during processing, the function returns 0.0.

    Parameters:
    window: list[dict]
        A list of dictionaries, where each dictionary contains a key "channels"
        with a dictionary of numerical values representing signal channels.

    Returns:
    float
        The variance of the signal channel values. Returns 0.0 if the input
        is empty or an exception occurs.
    """
    if not window:
        return 0.0
    try:
        channel_values = []
        for sample in window:
            ch = sample.get("channels", {})
            channel_values.extend(list(ch.values()))
        return float(np.var(channel_values))
    except Exception:
        return 0.0


def classify_window(window, window_size=180):
    """
    Classify a given window using a pre-loaded model and return classification results.

    This function processes a time-series sequence (window) to extract feature vectors, utilizes
    a pre-trained model to perform classification, and outputs the label with its confidence score
    along with probability distributions for all classes. If the model is not loaded or the sequence
    is too short, it returns an error message.

    Parameters:
    window: list or array-like
        The time-series data sequence to be classified.
    window_size: int, optional
        The number of data points the time-series window encompasses. Defaults to 180.

    Returns:
    dict
        A dictionary containing classification results. It includes:
        - `label` (str): The predicted class label.
        - `confidence` (float): The confidence score of the predicted class label.
        - `probabilities` (dict): A mapping of class labels to their respective probabilities.
        - `window_size` (int): The size of the given window.
        If an error occurs or requirements are not met, the dictionary contains an `error` key
        with the related error message.
    """
    global model, data_model
    if not model:
        return {"error": "Model not loaded"}
    if len(window) < 3:
        return {"error": "Window too small"}

    try:
        feature_vector = data_model.preprocess_sequence(window)
        probabilities = model.predict_proba([feature_vector])[0]
        class_probs = {label: float(prob) for label, prob in zip(model.classes_, probabilities)}
        best_idx = int(np.argmax(probabilities))
        label = model.classes_[best_idx]
        confidence = float(probabilities[best_idx])

        return {
            "label": label,
            "confidence": confidence,
            "probabilities": class_probs,
            "window_size": window_size
        }
    except Exception as e:
        return {"error": f"classify_window failed: {str(e)}"}


def python_main(model_name_input, json_sample, classify_trigger, window_sizes_input, data_dir_input, threshold_input):
    """
    Processes incoming data for gesture recognition, updates model parameters, manages
    the classification buffer, and performs gesture classification with thresholding,
    smoothing, and validation logic.

    Parameters
    ----------
    model_name_input : Any
        The new model name for possible update. Triggers a reload of the model if changed.
    json_sample : Any
        The sample data in JSON format. Appended to the rolling buffer for classification.
    classify_trigger : Any
        Triggers the classification process on the buffered samples if True.
    window_sizes_input : Any
        Input window sizes for classification, either as a JSON string or a list. Updates
        classification window sizes if changed.
    data_dir_input : Any
        Input directory of the data for the model. Re-initializes model-associated data if changed.
    threshold_input : Any
        New confidence threshold for accepting a classification. Updates if within the range [0, 1].

    Returns
    -------
    str
        A JSON-encoded string providing the classification result, error messages, or current
        buffer status. The classification result includes the smoothed label, confidence,
        average confidence, threshold value, window size, motion level, probabilities,
        and optionally status updates in case of parameter changes or updates.

    Raises
    ------
    Does not explicitly raise errors but handles invalid inputs by appending descriptive
    error messages in the JSON response.

    Notes
    -----
    This function dynamically updates model-related settings only when changes are detected.
    It includes internal validations for inputs, error handlers for invalid JSON or threshold
    values, and supports smoothing and motion-level heuristics for enhanced classification
    accuracy.
    """
    global data_model, model, rolling_buffer, window_sizes, confidence_threshold
    global model_name, _last_model_name, _last_window_sizes_raw, _last_data_dir, _last_threshold, prediction_history

    status_updates = []

    # --- Update dynamic parameters only when they change ---
    if model_name_input and model_name_input != _last_model_name:
        model_name = model_name_input
        _last_model_name = model_name_input
        status_updates.append(load_model())

    if data_dir_input and data_dir_input != _last_data_dir:
        data_dir = data_dir_input
        data_model = GestureDataModel(data_dir=DATA_DIR)
        _last_data_dir = data_dir_input
        status_updates.append(load_model())

    if window_sizes_input is not None:
        raw = window_sizes_input if isinstance(window_sizes_input, str) else json.dumps(window_sizes_input)
        if raw != _last_window_sizes_raw:
            try:
                parsed = json.loads(window_sizes_input) if isinstance(window_sizes_input, str) else window_sizes_input
                if isinstance(parsed, list) and all(isinstance(w, int) for w in parsed) and parsed:
                    window_sizes = parsed
                    max_size = max(window_sizes)
                    rolling_buffer = deque(list(rolling_buffer)[-max_size:], maxlen=max(max_size, 300))
                    _last_window_sizes_raw = raw
                    status_updates.append(f"Window sizes updated: {window_sizes}")
            except Exception:
                status_updates.append("Invalid window_sizes input (ignored)")

    if threshold_input is not None:
        try:
            thr_val = float(threshold_input)
            if 0 <= thr_val <= 1 and thr_val != _last_threshold:
                confidence_threshold = thr_val
                _last_threshold = thr_val
                status_updates.append(f"Confidence threshold updated: {confidence_threshold}")
        except Exception:
            status_updates.append("Invalid threshold input (ignored)")

    # --- Add new sample ---
    if json_sample:
        try:
            sample = json.loads(json_sample) if isinstance(json_sample, str) else json_sample
            rolling_buffer.append(sample)
        except Exception as e:
            return json.dumps({"error": f"Invalid sample: {str(e)}"})

    # --- Perform classification ---
    if classify_trigger:
        if not model:
            return json.dumps({"error": "Model not loaded"})

        if not rolling_buffer:
            return json.dumps({"error": "Empty buffer"})

        results = [classify_window(list(rolling_buffer)[-w:], w) for w in window_sizes if len(rolling_buffer) >= w]
        results = [r for r in results if "error" not in r]
        if not results:
            return json.dumps({"error": "No valid windows"})

        best_result = max(results, key=lambda r: r["confidence"])
        motion_level = signal_variance(list(rolling_buffer)[-best_result["window_size"]:])
        exceeds_threshold = best_result["confidence"] >= confidence_threshold

        label = best_result["label"] if exceeds_threshold else "unknown"

        # --- Additional heuristic: if motion is extremely low, treat as background ---
        if motion_level < 1e-5 and label == "unknown":
            label = "background"

        # --- Smooth predictions ---
        prediction_history.append(label)
        smoothed_label = max(set(prediction_history), key=prediction_history.count)
        avg_conf = float(np.mean([best_result["confidence"] for _ in prediction_history]))

        final_result = {
            "label": smoothed_label,
            "confidence": round(best_result["confidence"], 3),
            "confidence_avg": round(avg_conf, 3),
            "threshold": confidence_threshold,
            "window_size": best_result["window_size"],
            "motion_level": motion_level,
            "probabilities": best_result["probabilities"],
            "summary": f"{smoothed_label} ({best_result['confidence']:.2f}, w={best_result['window_size']})"
        }
        if status_updates:
            final_result["status"] = "; ".join(status_updates)

        return json.dumps(final_result)

    return json.dumps({
        "status": "; ".join(status_updates) if status_updates else f"Buffer size: {len(rolling_buffer)}"
    })


def python_finalize():
    """
    Finalizes the gesture classifier by clearing all associated resources and resetting
    global variables to their initial state.

    Clears the rolling buffer and prediction history to ensure no residual data is left
    when the classifier is shut down.

    Returns
    -------
    str
        A string message indicating successful finalization of the gesture classifier.
    """
    global model, rolling_buffer, prediction_history
    model = None
    rolling_buffer.clear()
    prediction_history.clear()
    return "Gesture classifier finalized"
