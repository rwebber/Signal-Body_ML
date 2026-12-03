# 🧠 Gesture Quality Analyzer (GQA) Data Preparation Workflow
### For Consistent, High-Quality Gesture Datasets

---

## ⚙️ Step 0: Project Setup

1. **Create your dataset folder structure:**
   ```
   _multifest/data/
    background_pure/
    background_non_gesture/
    punch/
    wave/
    swipe/
    ...
   ```
2. **Record your samples** using Isadora + your IMU system.  
   Keep recordings short and consistent — one clear action per file.

---

## 🌙 Step 1: Clean and Verify Background-Pure Data

**Goal:** Define baseline sensor noise (stationary, no body movement).

**Commands:**
```bash
python python_modules/GQA.py ./_multifest/data/gestures/background-pure --plot --review
```

**Actions:**
- Inspect energy plots — should be flat and quiet.
- Delete noisy or moving samples via review window.
- Optionally auto-remove bad data:
  ```bash
  python python_modules/GQA.py ./_multifest/data/gestures/background-pure --auto-delete-type gesture
  ```

**✅ Outcome:** Clean, stationary background samples representing true noise.

---

## 🧩 Step 2: Generate Calibration (Noise Thresholds)

**Command:**
```bash
python python_modules/GQA.py ./_multifest/data/gestures/background-pure --calibrate-from-pure
```

**Creates:**
```
./_multifest/data/gestures/background-pure/calibration.json
```

**✅ Outcome:** Reusable calibration defining:
- `global_scale` — normalization baseline
- `noise_floor`, `background_threshold`, `gesture_threshold`
- `motion_duration_threshold`

---

## 🧍 Step 3: Clean and Validate Background Non-Gesture Data

**Command:**
```bash
python python_modules/GQA.py ./_multifest/data/gestures/background-non-gesture --use-calibration ./_multifest/data/gestures/background-pure/calibration.json --plot --review
```

**Actions:**
- Delete samples classified as gestures.
- Verify most are **background_motion**.

**✅ Outcome:** “Idle motion” dataset representing normal in-between gesture movement.

---

## ✋ Step 4: Clean Gesture Samples (Per Gesture Type)

**Command (example for punch):**
```bash
python python_modules/GQA.py ./_multifest/data/gestures/punch --use-calibration ./_multifest/data/gestures/background-pure/calibration.json --plot --review
```

**Actions:**
- Delete poor or truncated gestures.
- Look for clean single peaks in the energy plot.
- Auto-delete poor samples:
  ```bash
  python python_modules/GQA.py ./_multifest/data/gestures/punch --use-calibration ./_multifest/data/gestures/background-pure/calibration.json --auto-delete-low 0.35
  ```

Repeat for each gesture type (wave, swipe, etc.).

**✅ Outcome:** High-quality, normalized gesture data ready for training.

---

## 🧹 Step 5: Cleanup and Verification

**Command:**
```bash
find . -type d -name "trash" -exec rm -rf {} +
```

Each folder will have a `gesture_quality_report.csv` summary.

---

## 🚀 Step 6: Train Your Model

**Benefits of Clean, Calibrated Data:**
- Consistent energy scale across all samples
- Clear separation between stillness and motion
- Better model accuracy and generalization

---

## 🧭 Optional Enhancements

| Goal | Command |
|------|----------|
| Auto-detect calibration if found | *(Future feature)* |
| Delete all gestures | `python GQA.py /folder --auto-delete-type gesture` |
| Quick re-analysis | `python GQA.py /folder --use-calibration calibration.json` |

---

## 💡 Quick Reference Cheatsheet

| Task | Command |
|------|----------|
| Analyze & review | `python GQA.py /folder --plot --review` |
| Auto-delete low-rated | `python GQA.py /folder --auto-delete-low 0.35` |
| Calibrate from pure | `python GQA.py /background_pure --calibrate-from-pure` |
| Use calibration | `python GQA.py /folder --use-calibration calibration.json` |
| Delete all of a type | `python GQA.py /folder --auto-delete-type gesture` |
| Permanent delete | Add `--permanent` |

---

## 🧩 The Logic Behind the Workflow

- **Background-Pure** → Defines sensor noise baseline  
- **Calibration** → Universal scaling for all recordings  
- **Background-Non-Gesture** → Represents idle motion  
- **Gestures** → Captures time-dependent motion patterns  
- **Consistent Cleanup** → Prevents noisy gestures from corrupting training

---

> **Pro Tip:** Keep your calibration.json file safe — reuse it whenever you expand your dataset.
