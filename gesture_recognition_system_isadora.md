# Gesture Recognition System for Isadora

This package provides a complete solution for time-series gesture classification in Isadora using the Pythoner actor. The system can collect, process, and classify gesture sequences from various sensor inputs like Kinect joints, IMU data, and more.

## Components

1. **Data Model (`py_gesture_data_model.py`)**: Core utility class for processing and managing gesture data.
2. **Collector/Trainer (`py_gesture_collector_trainer.py`)**: Script for collecting gesture examples and training models.
3. **Runtime Classifier (`py_gesture_runtime_classifier.py`)**: Script for real-time gesture classification.

## Setup

1. **Create a Virtual Environment**: Ensure you have the required packages by using the `requirements.txt` file.
2. **Configure Data Directory**: Set up a data directory structure following the pattern below (created automatically when running the scripts).

data_dir/ gestures/ wave_right/ 2025-09-29T12-00-31Z.json 
punch_left/ 2025-09-29T12-10-11Z.json
models/ rf_gesture_model.joblib 
cache/ schema.json

## Data Format

The system uses a flexible JSON format for representing sensor data:

### Per-sample JSON (one time step):
```
json {
  "time_ms": 0,
  "channels": {
    "joints/hip.x": 0.12,
    "joints/hip.y": 1.05,
    "joints/hip.z": 2.33,
    "imu/ax": -0.02,
    "imu/ay": 0.1,
    "imu/az": 0.98,
    "force/grip": 0.21
  },
  "meta": {
    "source": "kinect_v2",
    "subject_id": "A01",
    "gesture_label": "rotation",
    "sample_rate_hz": 30
  }
}
```

### Per-gesture JSON (stored on disk):
```
{
  "label": "rotation",
  "window_size": 180,
  "sample_rate_hz": 30,
  "sequence": [
    {
      "time_ms": 0,
      "channels": {
        "joints/hip.x": 0.12,
        "joints/hip.y": 1.05,
        "joints/hip.z": 2.33
      }
    },
    {
      "time_ms": 33,
      "channels": {
        "joints/hip.x": 0.14,
        "joints/hip.y": 1.08,
        "joints/hip.z": 2.35
      }
    }
  ],
  "schema": {
    "channel_list": [
      "joints/hip.x",
      "joints/hip.y",
      "joints/hip.z",
      "imu/ax",
      "imu/ay",
      "imu/az",
      "force/grip"
    ]
  }
}
```

## Using the Collector/Trainer

The collector/trainer script accepts the following inputs:

1. **start_trigger**: Initialize a new buffer for recording.
2. **record_trigger**: Add the current JSON sample to the buffer.
3. **stop_trigger**: Save the current buffer as a gesture example.
4. **json_sample**: The current sensor data in JSON format.
5. **gesture_label**: The class label for the gesture being recorded.
6. **window_size**: Optional window size in samples.
7. **data_dir**: Directory for storing data.
8. **train_now_trigger**: Trigger to train a model on all collected examples.

### Example Workflow

1. **Start Recording**: Activate `start_trigger`.
2. **Collect Samples**: Repeatedly send JSON samples while activating `record_trigger`.
3. **Save Gesture**: Activate `stop_trigger` after setting `gesture_label`.
4. **Repeat**: Collect multiple examples of each gesture type.
5. **Train Model**: Activate `train_now_trigger` to train and save the model.

## Using the Runtime Classifier

The runtime classifier script accepts the following inputs:

1. **json_sample**: The current sensor data in JSON format.
2. **classify_trigger**: Trigger to perform classification on the buffer.
3. **window_sizes**: Optional list of window sizes to classify.
4. **data_dir**: Directory containing the model and data.
5. **threshold**: Confidence threshold for classifications.

### Classification Output

The classification results are returned as a JSON string with the following structure:
```
json { 
"label": "wave_right",
"confidence": 0.92,
"exceeds_threshold": true,
"threshold": 0.6,
"window_size": 180,
"all_probabilities": { 
    "wave_right": 0.92,
    "punch_left": 0.05,
    "kick": 0.03 } 
}
```

## Preprocessing & Feature Engineering

The system automatically applies the following preprocessing steps to gesture data:

1. **Channel selection & ordering**: Maintains a consistent schema for features.
2. **Normalization**: Applies StandardScaler to normalize channel values.
3. **Temporal resampling**: Resamples sequences to a canonical length.
4. **Derived features**: Calculates velocity, acceleration, and magnitudes.
5. **Flattening**: Converts the [time × channels] matrix into a 1D feature vector.

## Technical Details

### Sliding Window Classification
The classifier maintains a rolling buffer of samples and can evaluate multiple window sizes simultaneously, enabling detection of gestures of varying durations.

### Model Hyperparameters
- **Window sizes**: Default is 180 samples, but can be customized.
- **Random Forest**: Uses 300 estimators, balanced class weights, and unlimited depth.
- **Confidence threshold**: Default is 0.6, adjustable via input parameter.

## Integration Tips

### Pythoner Actor Setup
1. Make sure all three Python scripts are in your Isadora project directory.
2. Configure two Pythoner actors in separate scenes:
   - One for collecting and training with `py_gesture_collector_trainer.py`
   - One for classification with `py_gesture_classification_system.py`

### Input Data Preparation
1. Format your sensor data according to the JSON schema.
2. Maintain consistent channel naming across all samples.
3. Consider preprocessing sensor data before sending it to the system.

### Performance Optimization
1. For large channel counts (e.g., 32 Kinect joints = 96 channels), consider reducing dimensions.
2. Adjust window sizes based on the temporal characteristics of your gestures.
3. For very fast gestures, you might need smaller window sizes (e.g., 90 samples).
4. For complex gestures, you might need larger window sizes (e.g., 300 samples).

## Tips for Best Results

1. **Collect Multiple Examples**: For each gesture type, collect 10+ examples for reliable classification.
2. **Consistent Movements**: Try to perform the same gesture consistently during recording.
3. **Clean Segmentation**: Start and stop recording precisely to capture just the gesture.
4. **Balanced Dataset**: Collect a similar number of examples for each gesture class.
5. **Test Thoroughly**: Validate your model with different performers and conditions.
6. **Adjust Thresholds**: Tune the confidence threshold based on your application's needs.

## Extending the System

- **Additional Sensors**: Add new channel types to your JSON samples.
- **Feature Engineering**: Modify `py_gesture_data_model.py` to add custom features.
- **Different Classifiers**: Replace RandomForest with other sklearn classifiers.
- **Multiple Models**: For advanced applications, train separate models for different window sizes.



