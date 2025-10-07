#!/usr/bin/env python3
"""
Sample Quality Analyzer (standalone)

Purpose
-------
Rate time-windowed gesture recordings (JSON files) for quality. The script:
- Auto-learns the JSON schema from the first valid file (sequence key, time key, channel structure).
- Extracts numeric channels into arrays (supports nested "channels" dict or flat numeric fields).
- Computes motion energy from acceleration deltas and/or quaternion angle deltas if present.
- Checks for length consistency, centered peak motion, start/end stillness, and signal integrity.
- Detects and properly scores background ("stillness") samples separately from gestures.
- Produces a per-file rating (0-1) and human-readable notes.
- Prints a sorted table and saves a CSV report in the same folder by default.

Use this in PowerShell:
- With CSV and without plot:
python .\python_modules\GQA.py "D:\OneDrive\Documents\_Troikatronix\TT_izzy ML project\_multifest\data\gestures\fist-thrust" --expected-len 30 --csv --no-plot-energy
- Without CSV and with plot:
python ./python_modules/GQA.py "D:/OneDrive/Documents/_Troikatronix/TT_izzy ML project/_multifest/data/gestures/fist-thrust" --expected-len 30 --no-csv --plot-energy

Cleanup:
python .\python_modules\GQA.py "D:\OneDrive\Documents\_Troikatronix\TT_izzy ML project\_multifest\data\gestures\fist-thrust" --expected-len 180 --no-csv --no-plot-energy --cleanup-lte 0.5

Background:
python  .\python_modules\GQA.py "D:\OneDrive\Documents\_Troikatronix\TT_izzy ML project\_multifest\data\gestures\background" --csv --no-plot-energy

Typical JSON (example)
----------------------
{
  "label": "thrust",
  "window_size": 180,
  "sample_rate_hz": 30,
  "sequence": [
    { "time_ms": 0, "channels": { "imu/acc.x": 0.01, "imu/acc.y": 0.0, "imu/acc.z": 0.98,
                                   "imu/quat.w": 0.44, "imu/quat.x": 0.52, "imu/quat.y": 0.49, "imu/quat.z": -0.53 } },
    ...
  ]
}

Usage
-----
python sample_quality_analyzer.py /path/to/folder \
    --expected-len 180 --csv --plot-energy false

Notes
-----
- If --expected-len is omitted, the script will use "window_size" from the first JSON when available.
- Only the top-level of the given folder is scanned (no recursion).
- The analyzer is robust to slightly different channel sets across files; missing values are treated as NaN.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------
# Utilities
# ---------------------------

def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v)


def soft_clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def moving_average(x: np.ndarray, k: int = 3) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[k:] - c[:-k]) / float(k)


def detect_sequence_key(d: Dict[str, Any]) -> Optional[str]:
    # Heuristic: find first top-level key whose value is a list of dicts, non-empty
    for k, v in d.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return k
    return None


def detect_time_key(sample: Dict[str, Any]) -> Optional[str]:
    # Common keys for time
    candidates = ["time_ms", "time", "t", "timestamp_ms", "timestamp"]
    for c in candidates:
        if c in sample and is_number(sample[c]):
            return c
    # Fallback: any numeric key
    for k, v in sample.items():
        if is_number(v) and "time" in k.lower():
            return k
    return None


def flatten_numeric_channels(sample: Dict[str, Any]) -> Dict[str, float]:
    """
    Return a flat mapping of channel_name -> numeric_value.
    If sample contains a 'channels' dict, use that. Otherwise, gather numeric scalars from sample.
    """
    if "channels" in sample and isinstance(sample["channels"], dict):
        return {str(k): float(v) for k, v in sample["channels"].items() if is_number(v)}
    # else: collect numeric scalars at this level only
    out = {}
    for k, v in sample.items():
        if is_number(v):
            out[str(k)] = float(v)
    return out


@dataclass
class LearnedSchema:
    sample_key: str
    time_key: Optional[str]
    channel_names: List[str]
    window_size: Optional[int]
    sample_rate_hz: Optional[float]


def learn_schema_from_first_file(data: Dict[str, Any]) -> LearnedSchema:
    sample_key = detect_sequence_key(data)
    if not sample_key:
        raise ValueError("Could not detect sequence key (e.g., 'sequence').")

    seq = data.get(sample_key, [])
    if not seq:
        raise ValueError("First file has empty sequence.")

    exemplar = seq[0]
    if not isinstance(exemplar, dict):
        raise ValueError("Sequence items must be dicts.")

    time_key = detect_time_key(exemplar)
    # Collect numeric channels from first N samples (to be robust)
    channel_set = set()
    N_probe = min(5, len(seq))
    for i in range(N_probe):
        ch = flatten_numeric_channels(seq[i])
        for k in ch.keys():
            channel_set.add(k)

    window_size = None
    sample_rate_hz = None
    for k in ["window_size", "window_len", "frames", "frame_count"]:
        if k in data and isinstance(data[k], int):
            window_size = int(data[k])
            break

    for k in ["sample_rate_hz", "sample_rate", "hz", "fps"]:
        if k in data and is_number(data[k]):
            sample_rate_hz = float(data[k])
            break

    channel_names = sorted(channel_set)
    if not channel_names:
        raise ValueError("No numeric channels detected in first file.")

    return LearnedSchema(
        sample_key=sample_key,
        time_key=time_key,
        channel_names=channel_names,
        window_size=window_size,
        sample_rate_hz=sample_rate_hz,
    )


# ---------------------------
# Energy computation
# ---------------------------

def quaternion_angle_delta(q1: np.ndarray, q2: np.ndarray) -> float:
    """
    Angle between two unit quaternions in radians.
    angle = 2 * arccos(|dot(q1, q2)|)
    """
    dot = np.dot(q1, q2)
    dot = max(-1.0, min(1.0, float(abs(dot))))
    return 2.0 * math.acos(dot)


def build_vectors_from_channels(arr: np.ndarray, names: List[str]) -> Dict[str, np.ndarray]:
    """
    Identify common vector groups by base name (prefix before .x/.y/.z or .w).
    Returns dict of base -> array with shape (frames, components)
    """
    bases: Dict[str, Dict[str, int]] = {}
    for idx, name in enumerate(names):
        if "." in name:
            base, comp = name.rsplit(".", 1)
            if comp.lower() in ("x", "y", "z", "w"):
                bases.setdefault(base, {})[comp.lower()] = idx

    vectors: Dict[str, np.ndarray] = {}
    frames = arr.shape[0]
    for base, comp_map in bases.items():
        order = ["w", "x", "y", "z"]
        comps = [c for c in order if c in comp_map]
        if not comps:
            continue
        vec = np.zeros((frames, len(comps)), dtype=float)
        for j, c in enumerate(comps):
            vec[:, j] = arr[:, comp_map[c]]
        vectors[base] = vec
    return vectors


def compute_motion_energy(values: np.ndarray, names: List[str], smooth_k: int = 1) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute per-frame motion energy from available channels.
    - Use quaternion angle deltas where a 4D (w,x,y,z) vector exists (base name contains 'quat').
    - Use L2 norm of diffs for 3D vectors (x,y,z) where available (e.g., accelerometer).
    - If neither exists, fall back to L1 norm of diffs across all channels.
    Returns (energy array of length frames-1, debug_info)
    """
    debug: Dict[str, Any] = {"components": []}

    if values.shape[0] < 2:
        return np.zeros((0,), dtype=float), debug

    vectors = build_vectors_from_channels(values, names)
    energy_terms: List[np.ndarray] = []

    # Quaternions
    for base, vec in vectors.items():
        base_l = base.lower()
        if "quat" in base_l and vec.shape[1] == 4:
            q = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9)
            angles = np.array([quaternion_angle_delta(q[i], q[i + 1]) for i in range(len(q) - 1)], dtype=float)
            energy_terms.append(angles)
            debug["components"].append(f"quat:{base}")

    # Accelerometers
    for base, vec in vectors.items():
        base_l = base.lower()
        if "acc" in base_l and vec.shape[1] >= 3:
            diffs = np.diff(vec[:, :3], axis=0)
            mag = np.linalg.norm(diffs, axis=1)
            energy_terms.append(mag)
            debug["components"].append(f"accel:{base}")

    # Fallback
    if not energy_terms:
        diffs = np.abs(np.diff(values, axis=0))
        mag = np.sum(diffs, axis=1)
        energy_terms.append(mag)
        debug["components"].append("fallback:all_channels_L1")

    # Combine and smooth
    energy = np.zeros_like(energy_terms[0])
    for term in energy_terms:
        m = min(len(energy), len(term))
        energy[:m] += term[:m]

    if smooth_k > 1:
        energy = moving_average(energy, k=smooth_k)

    return energy, debug


# ---------------------------
# Quality metrics (gesture + background)
# ---------------------------

@dataclass
class QualityParams:
    expected_len: Optional[int] = None
    len_tolerance: float = 0.10        # ±10%
    center_low: float = 0.40           # 40%
    center_high: float = 0.60          # 60%
    edge_frac: float = 0.15            # first/last 15% windows
    stillness_peak_ratio: float = 0.30 # start/end energy < 30% of peak
    nan_tolerance: float = 0.02        # <2% NaNs acceptable
    zero_run_warn: int = 6             # warn if >=6 consecutive zeros in energy


def evaluate_quality(energy: np.ndarray, frames: int, params: QualityParams) -> Dict[str, Any]:
    """
    Evaluate a gesture sample's quality or detect stable 'background' samples.
    Returns a dictionary of metrics and notes.
    """
    if len(energy) == 0:
        return {
            "length_ok": False,
            "peak_pct": np.nan,
            "centered": False,
            "stillness": False,
            "signal_ok": False,
            "score": 0.0,
            "notes": ["empty energy (too few frames)"],
            "is_background": False,
        }

    # Compute key statistics
    peak_idx = int(np.argmax(energy))
    peak_val = float(np.max(energy))
    peak_pct = 100.0 * peak_idx / max(1, len(energy))
    mean_energy = float(np.mean(energy))
    energy_ratio = peak_val / (mean_energy + 1e-9)

    # ---------------------------
    # Background detection
    # ---------------------------
    # A recording is considered background if it shows extremely low motion
    # across the window (no visible gesture energy burst).
    is_background = (peak_val < 0.05) and (energy_ratio < 3.0)

    if is_background:
        # For background samples, stillness is desirable.
        # Low total energy = higher score. Slight jitter lowers it slightly.
        score = 1.0 - soft_clamp01(mean_energy * 20.0)
        return {
            "length_ok": True,
            "peak_pct": np.nan,
            "centered": True,
            "stillness": True,
            "signal_ok": True,
            "score": score,
            "notes": [f"background stillness (mean energy {mean_energy:.4f})"],
            "is_background": True,
        }

    # ---------------------------
    # Gesture analysis (original logic)
    # ---------------------------
    centered = (params.center_low * 100.0) < peak_pct < (params.center_high * 100.0)

    n = len(energy)
    edge_n = max(1, int(params.edge_frac * n))
    start_e = float(np.mean(energy[:edge_n]))
    end_e = float(np.mean(energy[-edge_n:]))
    stillness = (start_e < params.stillness_peak_ratio * peak_val) and (end_e < params.stillness_peak_ratio * peak_val)

    length_ok = True
    if params.expected_len is not None:
        length_ok = abs(frames - params.expected_len) <= params.expected_len * params.len_tolerance

    nan_frac = float(np.mean(np.isnan(energy)))
    signal_ok = nan_frac <= params.nan_tolerance

    # Zero-run detection
    zero_run = 0
    max_zero_run = 0
    for v in energy:
        if v == 0.0:
            zero_run += 1
            max_zero_run = max(max_zero_run, zero_run)
        else:
            zero_run = 0

    score = np.mean([centered, length_ok, stillness, signal_ok])
    notes: List[str] = []
    if not length_ok: notes.append("length mismatch")
    if not centered: notes.append("off-center peak")
    if not stillness: notes.append("start/end motion high")
    if not signal_ok: notes.append(f"NaN energy {nan_frac*100:.1f}%")
    if max_zero_run >= params.zero_run_warn: notes.append(f"long zero-run ({max_zero_run})")
    if not notes: notes.append("good")

    return {
        "length_ok": bool(length_ok),
        "peak_pct": peak_pct,
        "centered": bool(centered),
        "stillness": bool(stillness),
        "signal_ok": bool(signal_ok),
        "score": float(score),
        "notes": notes,
        "peak_idx": int(peak_idx),
        "start_mean": start_e,
        "end_mean": end_e,
        "peak_val": peak_val,
        "max_zero_run": int(max_zero_run),
        "is_background": False,
    }


# ---------------------------
# File processing
# ---------------------------

def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_matrix(data: Dict[str, Any], schema: LearnedSchema) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Returns (values, time) where:
      - values is (frames, channels) ordered to schema.channel_names
      - time is (frames,) or None
    Missing channels become NaN.
    """
    seq = data.get(schema.sample_key, [])
    if not isinstance(seq, list) or not seq:
        return np.zeros((0, len(schema.channel_names))), None

    frames = len(seq)
    vals = np.full((frames, len(schema.channel_names)), np.nan, dtype=float)
    time = np.full((frames,), np.nan, dtype=float) if schema.time_key else None

    for i, s in enumerate(seq):
        if not isinstance(s, dict):
            continue
        channels = flatten_numeric_channels(s)
        for j, name in enumerate(schema.channel_names):
            if name in channels:
                vals[i, j] = channels[name]
        if time is not None:
            tv = s.get(schema.time_key)
            if is_number(tv):
                time[i] = float(tv)

    return vals, time


def analyze_folder(folder: str, expected_len: Optional[int], save_csv: bool, plot_energy: bool) -> pd.DataFrame:
    # Gather JSON files
    files = [f for f in os.listdir(folder) if f.lower().endswith(".json")]
    files.sort()
    if not files:
        raise FileNotFoundError("No .json files found in folder (top-level only).")

    # Learn schema from first valid file
    schema = None
    first_data = None
    for f in files:
        try:
            d = load_json(os.path.join(folder, f))
            schema = learn_schema_from_first_file(d)
            first_data = d
            break
        except Exception:
            continue
    if schema is None or first_data is None:
        raise RuntimeError("Failed to learn schema from any JSON file.")

    # Use window_size if expected_len not provided
    if expected_len is None and schema.window_size is not None:
        expected_len = schema.window_size

    params = QualityParams(expected_len=expected_len)
    records: List[Dict[str, Any]] = []

    # Analyze each file
    for fname in files:
        fpath = os.path.join(folder, fname)
        try:
            data = load_json(fpath)
            values, _time = extract_matrix(data, schema)
            frames = values.shape[0]
            energy, dbg = compute_motion_energy(values, schema.channel_names, smooth_k=1)
            metrics = evaluate_quality(energy, frames, params)
            sample_type = "background" if metrics.get("is_background") else "gesture"

            records.append({
                "file": fname,
                "label": str(data.get("label", data.get("meta", {}).get("gesture_label", "?"))),
                "type": sample_type,
                "frames": int(frames),
                "peak%": round(metrics["peak_pct"], 1) if not math.isnan(metrics["peak_pct"]) else np.nan,
                "length_ok": metrics["length_ok"],
                "centered": metrics["centered"],
                "stillness": metrics["stillness"],
                "signal_ok": metrics["signal_ok"],
                "rating": round(metrics["score"], 3),
                "notes": "; ".join(metrics["notes"]),
            })
        except Exception as e:
            records.append({
                "file": fname,
                "label": "?",
                "type": "error",
                "frames": 0,
                "peak%": np.nan,
                "length_ok": False,
                "centered": False,
                "stillness": False,
                "signal_ok": False,
                "rating": 0.0,
                "notes": f"error: {type(e).__name__}: {e}",
            })

    df = pd.DataFrame(records)
    df.sort_values(by=["type", "rating", "file"], ascending=[True, False, True], inplace=True)
    df.reset_index(drop=True, inplace=True)

    if save_csv:
        out_path = os.path.join(folder, "gesture_quality_report.csv")
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"[Saved] {out_path}")

    # Optional plotting
    if plot_energy and not df.empty:
        try:
            import matplotlib.pyplot as plt
            top_fname = str(df.iloc[0]["file"])
            top_data = load_json(os.path.join(folder, top_fname))
            values, _ = extract_matrix(top_data, schema)
            energy, _ = compute_motion_energy(values, schema.channel_names, smooth_k=3)
            plt.figure()
            plt.title(f"Energy over time: {top_fname}")
            plt.plot(np.arange(len(energy)), energy)
            plt.xlabel("Frame")
            plt.ylabel("Energy (a.u.)")
            plt.show()
        except Exception as e:
            print(f"[Plot skipped] {e}")

    # Pretty print
    display_cols = ["file", "label", "type", "frames", "peak%", "length_ok", "centered", "stillness",
                    "signal_ok", "rating", "notes"]
    print(df[display_cols].to_string(index=False))
    return df


# ---------------------------
# CLI
# ---------------------------

def parse_args(argv: Optional[Sequence[str]] = None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--expected-len", type=int, default=None)
    csv_group = parser.add_mutually_exclusive_group()
    csv_group.add_argument("--csv", dest="csv", action="store_true")
    csv_group.add_argument("--no-csv", dest="csv", action="store_false")
    parser.set_defaults(csv=False)
    plot_group = parser.add_mutually_exclusive_group()
    plot_group.add_argument("--plot-energy", dest="plot_energy", action="store_true")
    plot_group.add_argument("--no-plot-energy", dest="plot_energy", action="store_false")
    parser.set_defaults(plot_energy=False)
    parser.add_argument(
        "--cleanup-lte",
        type=float,
        default=None,
        help="After analysis, delete files whose rating <= this threshold (e.g., --cleanup-lte 0.5)"
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        print(f"Folder not found: {folder}")
        return 2
    try:
        results = analyze_folder(folder, expected_len=args.expected_len, save_csv=args.csv, plot_energy=args.plot_energy)
        if args.cleanup_lte is not None:
            deleted, total = cleanup_by_threshold(results, args.cleanup_lte, base_dir=folder)
            if total is None:
                print("[Warning] Cleanup requested but analysis results unavailable; no files deleted.")
            else:
                print(f"[Cleanup] Deleted {deleted} of {total} files with rating <= {args.cleanup_lte}")
    except Exception as e:
        print(f"[Error] {type(e).__name__}: {e}")
        return 1
    return 0


def cleanup_by_threshold(results, threshold: float, base_dir: str) -> tuple[int, Optional[int]]:
    """
    Delete files with rating <= threshold.
    """
    import os

    if results is None:
        return (0, None)

    if isinstance(results, (list, tuple)) and len(results) == 2:
        first, second = results[0], results[1]
        if hasattr(first, "iterrows") or isinstance(first, (list, tuple, dict)):
            results = first

    items = []
    if hasattr(results, "iterrows") and hasattr(results, "columns"):
        for _, row in results.iterrows():
            p = None
            for key in ("file", "path", "filepath"):
                if key in row and row[key] is not None:
                    p = row[key]
                    break
            r = row["rating"] if "rating" in row else None
            if p is not None and r is not None:
                items.append((p, r))
    else:
        iterable = results
        if isinstance(results, dict):
            iterable = [results]
        def extract(item):
            if isinstance(item, dict):
                p = item.get("path") or item.get("file") or item.get("filepath")
                r = item.get("rating")
                return (p, r)
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                return (item[0], item[1])
            return (None, None)
        for it in iterable:
            p, r = extract(it)
            if p is not None and r is not None:
                items.append((p, r))

    if not items:
        return (0, 0)

    to_delete = []
    for p, r in items:
        try:
            r_val = float(r)
        except Exception:
            continue
        if r_val <= threshold:
            full_path = p if os.path.isabs(p) else os.path.join(base_dir, p)
            to_delete.append(full_path)

    deleted = 0
    for fp in to_delete:
        try:
            if os.path.isfile(fp):
                os.remove(fp)
                deleted += 1
        except Exception as e:
            print(f"[Cleanup Warning] Could not delete '{fp}': {e}")

    return (deleted, len(items))


if __name__ == "__main__":
    raise SystemExit(main())
