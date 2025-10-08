#!/usr/bin/env python3
"""
GQA.py — Gesture Quality Analyzer (Calibrated Edition)
------------------------------------------------------
Analyzes gesture JSON files in a folder (non-recursive). Learns schema,
computes motion metrics, and classifies samples into:
    - gesture
    - background_motion
    - background_pure

🧭 Supports calibration using background-pure samples to establish
    a global noise floor and consistent energy scaling.

It rates sample quality, saves a CSV report, and can:
  • Plot summary charts
  • Interactively review files (keep/delete)
  • Auto-delete low-rated files
  • Auto-delete all files of a given type
  • Calibrate thresholds from background-pure data

────────────────────────────────────────────
🔧 Dependencies:
    pip install numpy pandas matplotlib colorama scipy

────────────────────────────────────────────
📁 Basic Analysis:
    python GQA.py /path/to/json/folder

📊 Generate Summary Plots:
    python GQA.py /path/to/json/folder --plot

🧩 Calibrate from Background-Pure Folder:
    python GQA.py /path/to/background-pure --calibrate-from-pure

⚙️ Analyze Using Saved Calibration:
    python GQA.py /path/to/data --use-calibration /path/to/calibration.json

👁️ Interactive Review:
    python GQA.py /path/to/json/folder --review
      [Enter] keep
      [d] delete (moves to trash/)
      [s] skip
      [q] quit

🗂️ Delete by Type (gesture, background_motion, background_pure):
    python GQA.py /path/to/json/folder --auto-delete-type gesture

────────────────────────────────────────────
"""

import os
import sys
import json
import argparse
import shutil
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import skew
from colorama import init as colorama_init, Fore, Style

import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("TkAgg")

# ----------------------------- Data Classes ----------------------------- #

@dataclass
class Schema:
    sample_key: str
    channel_path: List[str]
    time_key: Optional[str] = "time_ms"
    label_key: Optional[str] = "label"
    channel_list: Optional[List[str]] = None


@dataclass
class Metrics:
    file: str
    label: str
    frames: int
    type_detailed: str
    peak_idx: int
    peak_val: float
    peak_pct: float
    energy_mean: float
    energy_std: float
    energy_p95: float
    energy_smoothness: float
    energy_skewness: float
    motion_duration: int
    symmetry: float
    length_ok: bool
    rating: float
    notes: str

# ----------------------------- Utilities ----------------------------- #

def list_json_files(folder: str) -> List[str]:
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".json")]

def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)

def find_schema(first_json: Dict[str, Any]) -> Schema:
    candidates = ["sequence", "samples", "frames", "data"]
    sample_key = None
    for key in candidates:
        if key in first_json and isinstance(first_json[key], list) and len(first_json[key]) > 0:
            sample_key = key
            break
    if sample_key is None:
        for key, val in first_json.items():
            if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
                sample_key = key
                break
    if sample_key is None:
        raise ValueError("No sample list found in JSON.")

    sample0 = first_json[sample_key][0]
    channel_path = []
    channel_list = None
    if "channels" in sample0 and isinstance(sample0["channels"], dict):
        channel_path = ["channels"]
        channel_list = list(sample0["channels"].keys())
    else:
        excluded = {"time_ms", "meta"}
        channel_list = [k for k, v in sample0.items() if k not in excluded and isinstance(v, (int, float))]

    time_key = "time_ms" if "time_ms" in sample0 else None
    label_key = "label" if "label" in first_json else None
    return Schema(sample_key, channel_path, time_key, label_key, channel_list)

def extract_channels(sample: Dict[str, Any], schema: Schema) -> Dict[str, float]:
    node = sample
    for key in schema.channel_path:
        node = node.get(key, {})
    return {k: float(v) for k, v in node.items() if isinstance(v, (int, float))}

def extract_label(top: Dict[str, Any], schema: Schema) -> str:
    if schema.label_key and schema.label_key in top:
        return str(top[schema.label_key])
    return str(top.get("meta", {}).get("gesture_label", "unknown"))

def quaternion_delta_angles(qw, qx, qy, qz):
    quats = np.stack([qw, qx, qy, qz], axis=1)
    quats /= np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8, None)
    for i in range(1, len(quats)):
        if np.dot(quats[i - 1], quats[i]) < 0:
            quats[i] = -quats[i]
    dq = np.clip(np.abs(np.sum(quats[1:] * quats[:-1], axis=1)), -1.0, 1.0)
    delta = 2.0 * np.arccos(dq)
    return np.insert(delta, 0, 0.0)

# ----------------------------- Calibration ----------------------------- #

def compute_energy_framewise_with_scale(channel_mat: Dict[str, np.ndarray],
                                        global_scale: Optional[float] = None) -> np.ndarray:
    eps = 1e-9
    energy = None
    acc_keys = ["imu/acc.x", "imu/acc.y", "imu/acc.z", "acc.x", "acc.y", "acc.z"]
    acc_present = all(k in channel_mat for k in acc_keys[:3]) or all(k in channel_mat for k in acc_keys[3:6])
    if acc_present:
        if all(k in channel_mat for k in acc_keys[:3]):
            ax, ay, az = [channel_mat[k] for k in acc_keys[:3]]
        else:
            ax, ay, az = [channel_mat[k] for k in acc_keys[3:6]]
        dacc = np.linalg.norm(np.diff(np.stack([ax, ay, az], axis=1), axis=0), axis=1)
        energy = np.insert(dacc, 0, 0.0)

    quat_keys = ["imu/quat.w", "imu/quat.x", "imu/quat.y", "imu/quat.z",
                 "quat.w", "quat.x", "quat.y", "quat.z"]
    has_quat = all(k in channel_mat for k in quat_keys[:4]) or all(k in channel_mat for k in quat_keys[4:8])
    if has_quat:
        if all(k in channel_mat for k in quat_keys[:4]):
            qw, qx, qy, qz = [channel_mat[k] for k in quat_keys[:4]]
        else:
            qw, qx, qy, qz = [channel_mat[k] for k in quat_keys[4:8]]
        dquat = quaternion_delta_angles(qw, qx, qy, qz)
        energy = dquat if energy is None else (energy + dquat)

    if energy is None:
        arr = np.stack(list(channel_mat.values()), axis=1)
        d = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        energy = np.insert(d, 0, 0.0)

    if global_scale is not None and global_scale > eps:
        energy = np.clip(energy / global_scale, 0, 1)
    else:
        maxe = np.max(energy)
        if maxe > eps:
            energy = energy / maxe
    return energy

def calibrate_thresholds_from_pure(files: List[str], schema: Schema) -> Dict[str, float]:
    pure_means, pure_p95s, pure_durations = [], [], []
    for path in files:
        top = load_json(path)
        label = extract_label(top, schema).lower()
        if "background" not in label:
            continue
        samples = top.get(schema.sample_key, [])
        if not samples:
            continue
        channel_mat = {}
        for s in samples:
            for k, v in extract_channels(s, schema).items():
                channel_mat.setdefault(k, []).append(v)
        for k in channel_mat:
            channel_mat[k] = np.array(channel_mat[k], float)
        energy = compute_energy_framewise_with_scale(channel_mat, None)
        pure_means.append(np.mean(energy))
        pure_p95s.append(np.percentile(energy, 95))
        half = 0.5 * np.max(energy)
        above = np.where(energy >= half)[0]
        pure_durations.append(int((above[-1] - above[0] + 1) if len(above) else 0))

    if not pure_means:
        return dict(global_scale=1.0, noise_floor=0.02,
                    bg_energy_threshold=0.15, gesture_energy_threshold=0.25,
                    motion_duration_threshold=30)

    median_p95, median_mean = np.median(pure_p95s), np.median(pure_means)
    global_scale = max(1e-6, median_p95 * 5.0)
    noise_floor = median_mean / global_scale
    return dict(
        global_scale=global_scale,
        noise_floor=noise_floor,
        bg_energy_threshold=max(0.08, noise_floor * 3.0),
        gesture_energy_threshold=max(0.20, noise_floor * 7.0),
        motion_duration_threshold=int(np.median(pure_durations) + 5)
    )

# ----------------------------- Metrics ----------------------------- #

def compute_metrics_for_file(path: str, schema: Schema, expected_len: Optional[int] = None,
                             calibration: Optional[Dict[str, float]] = None) -> Tuple[Metrics, np.ndarray]:
    top = load_json(path)
    label = extract_label(top, schema)
    samples = top.get(schema.sample_key, [])
    if not samples:
        raise ValueError(f"No samples in {path}")

    channel_mat = {}
    for s in samples:
        for k, v in extract_channels(s, schema).items():
            channel_mat.setdefault(k, []).append(v)
    for k in channel_mat:
        channel_mat[k] = np.array(channel_mat[k], float)

    energy = compute_energy_framewise_with_scale(channel_mat,
                                                 calibration["global_scale"] if calibration else None)
    n = len(energy)
    peak_idx = int(np.argmax(energy))
    peak_val = float(np.max(energy))
    mean_e = float(np.mean(energy))
    energy_std = float(np.std(energy))
    energy_p95 = float(np.percentile(energy, 95))
    diffs = np.diff(energy) if n > 1 else np.array([0.0])
    energy_smoothness = float(np.clip(1.0 - np.std(diffs) / (mean_e + 1e-6), 0.0, 1.0))
    half = 0.5 * peak_val
    above = np.where(energy >= half)[0]
    duration = int((above[-1] - above[0] + 1) if len(above) else 0)
    energy_skewness = float(skew(energy)) if n > 2 else 0.0

    BACKGROUND_ENERGY_THRESHOLD = calibration["bg_energy_threshold"] if calibration else 0.15
    GESTURE_ENERGY_THRESHOLD = calibration["gesture_energy_threshold"] if calibration else 0.25
    MOTION_DURATION_THRESHOLD = calibration["motion_duration_threshold"] if calibration else 30
    noise_floor = calibration["noise_floor"] if calibration else 0.02

    lbl = label.lower()
    if "pure" in lbl:
        if mean_e < BACKGROUND_ENERGY_THRESHOLD and duration < MOTION_DURATION_THRESHOLD:
            type_detailed = "background_pure"
        elif mean_e < GESTURE_ENERGY_THRESHOLD:
            type_detailed = "background_motion"
        else:
            type_detailed = "gesture"
    elif "motion" in lbl:
        if mean_e > GESTURE_ENERGY_THRESHOLD or duration > MOTION_DURATION_THRESHOLD + 20:
            type_detailed = "gesture"
        else:
            type_detailed = "background_motion"
    else:
        if mean_e > GESTURE_ENERGY_THRESHOLD or energy_p95 > BACKGROUND_ENERGY_THRESHOLD * 2.5:
            type_detailed = "gesture"
        elif mean_e > BACKGROUND_ENERGY_THRESHOLD:
            type_detailed = "background_motion"
        else:
            type_detailed = "background_pure"

    if type_detailed == "background_pure" and mean_e > noise_floor * 3:
        type_detailed = "background_motion"

    rating = max(0.0, 1.0 - energy_std)
    notes = "auto-rated"
    return Metrics(os.path.basename(path), label, n, type_detailed, peak_idx, peak_val, 100 * peak_idx / max(1, n - 1),
                   mean_e, energy_std, energy_p95, energy_smoothness, energy_skewness,
                   duration, 0.5, True, rating, notes), energy

# ----------------------------- Folder Analysis ----------------------------- #

def color_for_rating(r: float) -> str:
    if r >= 0.8: return Fore.GREEN
    if r >= 0.5: return Fore.YELLOW
    return Fore.RED

def analyze_folder(folder: str, plot=False, review=False, auto_delete_low=None,
                   permanent=False, csv_name="gesture_quality_report.csv",
                   expected_len=None, auto_delete_type=None,
                   calibrate_from_pure=False, use_calibration=None):
    colorama_init()
    files = list_json_files(folder)
    if not files:
        print("No JSON files found.")
        return pd.DataFrame()

    schema = find_schema(load_json(files[0]))
    calibration = None
    if use_calibration:
        with open(use_calibration, "r") as f:
            calibration = json.load(f)
        print(f"[Calibration] Loaded from {use_calibration}: {calibration}")
    elif calibrate_from_pure:
        calibration = calibrate_thresholds_from_pure(files, schema)
        cal_path = os.path.join(folder, "calibration.json")
        with open(cal_path, "w") as f:
            json.dump(calibration, f, indent=2)
        print(f"[Calibration] Saved to {cal_path}\n{calibration}")

    records, energies = [], {}
    for path in files:
        try:
            m, e = compute_metrics_for_file(path, schema, expected_len, calibration)
            energies[path], records = e, records + [asdict(m)]
        except Exception as err:
            print(f"{Fore.RED}Error: {path}: {err}{Style.RESET_ALL}")

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(folder, csv_name), index=False)
    print(f"\nSaved report: {csv_name}")

    if calibration:
        print("\n[Calibration Summary]")
        for k, v in calibration.items():
            print(f"  {k}: {v}")

    # Color summary
    for t in ["gesture", "background_motion", "background_pure"]:
        subset = df[df["type_detailed"] == t].head(5)
        if subset.empty: continue
        print(f"\n{Style.BRIGHT}{t.upper()}{Style.RESET_ALL}")
        for _, row in subset.iterrows():
            c = color_for_rating(row["rating"])
            print(f" {c}{row['rating']:.3f}{Style.RESET_ALL}  {row['file']}  "
                  f"frames={row['frames']}  meanE={row['energy_mean']:.3f}")

    # Deletion options
    if auto_delete_low is not None:
        trash = os.path.join(folder, "trash")
        os.makedirs(trash, exist_ok=True)
        low = df[df["rating"] < auto_delete_low]
        for f in low["file"]:
            src = os.path.join(folder, f)
            if os.path.exists(src):
                if permanent: os.remove(src)
                else: shutil.move(src, os.path.join(trash, f))
        print(f"Deleted {len(low)} files below rating {auto_delete_low}")

    if auto_delete_type:
        trash = os.path.join(folder, "trash")
        os.makedirs(trash, exist_ok=True)
        sub = df[df["type_detailed"] == auto_delete_type]
        for f in sub["file"]:
            src = os.path.join(folder, f)
            if os.path.exists(src):
                if permanent: os.remove(src)
                else: shutil.move(src, os.path.join(trash, f))
        print(f"Deleted {len(sub)} of type {auto_delete_type}")

    if plot: plot_summaries(df, energies, folder)
    if review: interactive_review(df, energies, folder, permanent)
    return df

# ----------------------------- Plotting & Review ----------------------------- #

def plot_summaries(df, energies, folder):
    out = os.path.join(folder, "analysis_plots")
    os.makedirs(out, exist_ok=True)
    plt.figure()
    df["type_detailed"].value_counts().plot(kind="bar")
    plt.title("Counts by Type")
    plt.savefig(os.path.join(out, "counts.png")); plt.close()

    plt.figure()
    for t in df["type_detailed"].unique():
        plt.hist(df[df["type_detailed"]==t]["rating"], bins=20, alpha=0.5, label=t)
    plt.legend(); plt.title("Rating Distributions")
    plt.savefig(os.path.join(out, "ratings.png")); plt.close()
    print(f"Saved plots to {out}")

def interactive_review(df, energies, folder, permanent=False):
    trash = os.path.join(folder, "trash")
    if not permanent: os.makedirs(trash, exist_ok=True)
    review_df = df.sort_values(by="rating", ascending=True)
    for _, row in review_df.iterrows():
        name, file = row["file"], os.path.join(folder, row["file"])
        energy = None
        for k in energies.keys():
            if os.path.basename(k) == name:
                energy = energies[k]; break
        plt.figure()
        plt.plot(energy)
        plt.title(f"{name} | {row['type_detailed']} ({row['rating']:.2f})")
        plt.show()
        ans = input("Keep [Enter], Delete [d], Quit [q]: ").strip().lower()
        if ans == "d":
            if permanent: os.remove(file)
            else: shutil.move(file, os.path.join(trash, name))
            print(f"Deleted {name}")
        elif ans == "q": break

# ----------------------------- CLI ----------------------------- #

def parse_args(argv):
    p = argparse.ArgumentParser(description="Gesture Quality Analyzer (Calibrated)")
    p.add_argument("folder")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--review", action="store_true")
    p.add_argument("--auto-delete-low", type=float)
    p.add_argument("--auto-delete-type", type=str)
    p.add_argument("--permanent", action="store_true")
    p.add_argument("--csv-name", type=str, default="gesture_quality_report.csv")
    p.add_argument("--expected-len", type=int)
    p.add_argument("--calibrate-from-pure", action="store_true")
    p.add_argument("--use-calibration", type=str)
    return p.parse_args(argv)

def main(argv):
    args = parse_args(argv)
    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        print(f"Folder not found: {folder}")
        return 1
    analyze_folder(folder, args.plot, args.review, args.auto_delete_low,
                   args.permanent, args.csv_name, args.expected_len,
                   args.auto_delete_type, args.calibrate_from_pure,
                   args.use_calibration)
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
