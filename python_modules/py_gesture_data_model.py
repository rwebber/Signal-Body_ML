import os
import json
import numpy as np
from datetime import datetime
import scipy.signal
from sklearn.preprocessing import StandardScaler


class GestureDataModel:
    """
    Data model for handling gesture data in the time-series classification system.
    Provides utilities for processing, storing, and loading gesture sequences.
    """

    def __init__(self, data_dir="./data"):
        """
        Initialize the gesture data model.

        Args:
            data_dir: Root directory for storing gesture data and models
        """
        self.data_dir = data_dir
        self.gestures_dir = os.path.join(data_dir, "gestures")
        self.models_dir = os.path.join(data_dir, "models")
        self.cache_dir = os.path.join(data_dir, "cache")

        # Create necessary directories
        # for dir_path in [self.data_dir, self.gestures_dir, self.models_dir, self.cache_dir]:
        #     if not os.path.exists(dir_path):
        #         os.makedirs(dir_path)
        for dir_path in [self.data_dir, self.gestures_dir, self.models_dir, self.cache_dir]:
            try:
                os.makedirs(dir_path, exist_ok=True)
            except PermissionError:
                print(f"[Error] Cannot create {dir_path}. Try setting a writable data_dir.")

        # Schema information
        self.channel_list = []
        self.canonical_length = 180  # Default canonical length for resampling
        self.last_feature_names = []  # Optional: stores list of last features created

    # -------------------------------------------------------------------------
    # Data Handling
    # -------------------------------------------------------------------------

    def init_buffer(self):
        """Initialize an empty sequence buffer"""
        return []

    def add_to_buffer(self, buffer, sample_json):
        """
        Add a parsed sample to the buffer.

        Args:
            buffer: The buffer to append to
            sample_json: JSON string containing sample data

        Returns:
            Updated buffer with new sample added
        """
        try:
            sample = json.loads(sample_json) if isinstance(sample_json, str) else sample_json
            buffer.append(sample)
            return buffer
        except json.JSONDecodeError:
            raise ValueError("Invalid JSON format for sample")

    def save_gesture(self, buffer, label, window_size=None, sample_rate_hz=30):
        """
        Validate, process and save a gesture sequence to disk.

        Args:
            buffer: List of sample dictionaries
            label: Gesture class label (e.g., "wave_right")
            window_size: Number of samples in the sequence
            sample_rate_hz: Sample rate in Hz

        Returns:
            Path to the saved file
        """
        if not buffer:
            raise ValueError("Empty buffer, cannot save gesture")

        # Create label directory if it doesn't exist
        label_dir = os.path.join(self.gestures_dir, label)
        if not os.path.exists(label_dir):
            os.makedirs(label_dir)

        # Generate unique filename based on timestamp
        timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H-%M-%SZ")
        filename = f"{timestamp}.json"
        file_path = os.path.join(label_dir, filename)

        # Extract channel list from first sample if available
        if 'channels' in buffer[0]:
            channel_list = list(buffer[0]['channels'].keys())
        else:
            channel_list = list(buffer[0].keys())
            for ignore in ['time_ms', 'meta']:
                if ignore in channel_list:
                    channel_list.remove(ignore)

        # Create gesture data structure
        gesture_data = {
            "label": label,
            "window_size": window_size or len(buffer),
            "sample_rate_hz": sample_rate_hz,
            "sequence": buffer,
            "schema": {"channel_list": channel_list}
        }

        with open(file_path, 'w') as f:
            json.dump(gesture_data, f, indent=2)

        return file_path

    def load_gesture(self, file_path):
        """Load a gesture sequence from a file"""
        with open(file_path, 'r') as f:
            return json.load(f)

    def load_all_gestures(self):
        """Load all gesture files from all label directories"""
        all_gestures = []
        for label in os.listdir(self.gestures_dir):
            label_dir = os.path.join(self.gestures_dir, label)
            if not os.path.isdir(label_dir):
                continue
            if label.lower() == "trash":
                continue
            for filename in os.listdir(label_dir):
                if filename.endswith('.json'):
                    file_path = os.path.join(label_dir, filename)
                    try:
                        gesture_data = self.load_gesture(file_path)
                        all_gestures.append(gesture_data)
                    except Exception as e:
                        print(f"Error loading {file_path}: {e}")
        return all_gestures

    # -------------------------------------------------------------------------
    # Preprocessing Steps
    # -------------------------------------------------------------------------

    def extract_channels_from_sequence(self, sequence):
        """
        Extract channel data from a sequence of samples.
        """
        channel_data = {}
        if 'channels' in sequence[0]:
            available_channels = list(sequence[0]['channels'].keys())
            for channel in available_channels:
                channel_data[channel] = np.array([
                    sample['channels'][channel] for sample in sequence
                    if channel in sample.get('channels', {})
                ])
        else:
            keys = set(sequence[0].keys()) - {'time_ms', 'meta'}
            for channel in keys:
                channel_data[channel] = np.array([
                    sample[channel] for sample in sequence if channel in sample
                ])
        return channel_data

    def resample_channel_data(self, channel_data, target_length):
        """
        Resample all channels to a target length using scipy.signal.resample.
        """
        resampled_data = {}
        for ch, values in channel_data.items():
            original_length = len(values)
            if original_length == target_length:
                resampled_data[ch] = values
            elif original_length > 1:
                resampled_data[ch] = scipy.signal.resample(values, target_length)
            else:
                resampled_data[ch] = np.repeat(values[0], target_length)
        return resampled_data

    def normalize_channel_data(self, channel_data):
        """
        Normalize channel data using StandardScaler (zero mean, unit variance).
        """
        normalized_data = {}
        for ch, values in channel_data.items():
            if np.std(values) < 1e-10:
                normalized_data[ch] = values
                continue
            scaler = StandardScaler()
            normalized_data[ch] = scaler.fit_transform(values.reshape(-1, 1)).flatten()
        return normalized_data

    # -------------------------------------------------------------------------
    # Derived Features
    # -------------------------------------------------------------------------

    def compute_derived_features(self, channel_data):
        """
        Compute derived features from channel data.
        Adds per-channel derivatives, quaternion rotation deltas, and magnitudes.
        """
        enhanced_data = channel_data.copy()

        # --- Compute derivatives (velocity & acceleration) ---
        for ch_name, values in channel_data.items():
            vel = np.gradient(values)
            acc = np.gradient(vel)
            # Clip extreme values to stabilize model
            enhanced_data[f"{ch_name}_vel"] = np.clip(vel, -5, 5)
            enhanced_data[f"{ch_name}_acc"] = np.clip(acc, -5, 5)

        # --- Quaternion Angular Change & Velocity ---
        quat_keys = ["quat.w", "quat.x", "quat.y", "quat.z"]
        has_quat = all(any(qk in ch for ch in channel_data.keys()) for qk in quat_keys)

        if has_quat:
            try:
                q_w = channel_data.get("imu/quat.w", channel_data.get("quat.w"))
                q_x = channel_data.get("imu/quat.x", channel_data.get("quat.x"))
                q_y = channel_data.get("imu/quat.y", channel_data.get("quat.y"))
                q_z = channel_data.get("imu/quat.z", channel_data.get("quat.z"))
                quats = np.stack([q_w, q_x, q_y, q_z], axis=1)

                # Normalize
                norms = np.linalg.norm(quats, axis=1, keepdims=True)
                quats = quats / np.clip(norms, 1e-8, None)

                # Fix +q/-q flip issue
                for i in range(1, len(quats)):
                    if np.dot(quats[i-1], quats[i]) < 0:
                        quats[i] = -quats[i]

                # Compute angular change (Δangle)
                dq = np.sum(quats[1:] * quats[:-1], axis=1)
                dq = np.clip(np.abs(dq), -1.0, 1.0)
                delta_angles = 2 * np.arccos(dq)
                delta_angles = np.insert(delta_angles, 0, 0.0)
                enhanced_data["imu/dquat.angle"] = delta_angles

                # Angular velocity (approx degrees/sec)
                sample_rate = 30.0
                enhanced_data["imu/dquat.vel"] = np.degrees(delta_angles * sample_rate)

            except Exception as e:
                print(f"Warning: Quaternion delta computation failed: {e}")

        # --- Compute 3D magnitudes for X/Y/Z groups ---
        prefix_groups = {}
        for ch_name in channel_data.keys():
            parts = ch_name.split('.')
            if len(parts) >= 2:
                prefix = parts[0]
                prefix_groups.setdefault(prefix, []).append(ch_name)

        for prefix, ch_list in prefix_groups.items():
            if len(ch_list) >= 3:
                x = channel_data.get(f"{prefix}.x")
                y = channel_data.get(f"{prefix}.y")
                z = channel_data.get(f"{prefix}.z")
                if x is not None and y is not None and z is not None:
                    mag = np.sqrt(x**2 + y**2 + z**2)
                    enhanced_data[f"{prefix}.magnitude"] = mag

        # Store feature names for debugging/inspection
        self.last_feature_names = sorted(enhanced_data.keys())
        return enhanced_data

    # -------------------------------------------------------------------------
    # Feature Flattening
    # -------------------------------------------------------------------------

    def flatten_to_feature_vector(self, channel_data):
        """
        Flatten all channel data into a single feature vector.
        """
        sorted_channels = sorted(channel_data.keys())
        feature_vector = np.concatenate([channel_data[ch] for ch in sorted_channels])
        return feature_vector

    def preprocess_sequence(self, sequence, target_length=None):
        """
        Preprocess a gesture sequence into a flattened feature vector.
        Pipeline: extract → resample → normalize → derive → flatten
        """
        if not target_length:
            target_length = self.canonical_length

        ch_data = self.extract_channels_from_sequence(sequence)
        resampled = self.resample_channel_data(ch_data, target_length)
        normalized = self.normalize_channel_data(resampled)
        enhanced = self.compute_derived_features(normalized)
        feature_vector = self.flatten_to_feature_vector(enhanced)
        return feature_vector

    # -------------------------------------------------------------------------
    # Schema Persistence
    # -------------------------------------------------------------------------

    def get_channel_schema(self, sample):
        """Extract channel names from a sample."""
        if 'channels' in sample:
            return list(sample['channels'].keys())
        keys = list(sample.keys())
        for ignore in ['time_ms', 'meta']:
            if ignore in keys:
                keys.remove(ignore)
        return keys

    def save_schema(self, channel_list):
        """Save channel schema to cache."""
        schema = {"channel_list": channel_list}
        path = os.path.join(self.cache_dir, "schema.json")
        with open(path, 'w') as f:
            json.dump(schema, f, indent=2)

    def load_schema(self):
        """Load channel schema from cache."""
        path = os.path.join(self.cache_dir, "schema.json")
        if os.path.exists(path):
            with open(path, 'r') as f:
                schema = json.load(f)
                return schema.get("channel_list", [])
        return None


if __name__ == "__main__":
    from py_gesture_data_model import GestureDataModel

    model = GestureDataModel()
    gesture = model.load_gesture("D:/OneDrive/Documents/_Troikatronix/TT_izzy ML project/_multifest/data/gestures/fist-thrust/2025-10-03T15-53-59Z.json")

    vec = model.preprocess_sequence(gesture["sequence"])
    print("Feature vector length:", len(vec))
    print("Example features:", model.last_feature_names[:10])