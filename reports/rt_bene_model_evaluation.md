# DriveGuard AI — RT-BENE Eye-State CNN Model Evaluation Report (Milestone 7B)

**Generated:** 2026-10-31 17:57:24 UTC  
**Project:** DriveGuard AI (₹0 Budget Autonomous Driver Safety System)  
**Model Architecture:** DriveEyeNet (104,105 parameters, 406.7 KB)  
**Dataset:** RT-BENE (*A Dataset and Baselines for Real-Time Blink Estimation in Natural Environments*, Zenodo Record 3685316)  
**Validation Status:** Evaluated on Official Validation Split (Fold 3: `s000`, `s011`, `s015`, `s016`)  

---

## 1. Executive Summary & Core Results

DriveEyeNet was trained on 150,618 eye images across 12 subjects (Folds 0–2) using Weighted Binary Cross-Entropy ($w_{\text{pos}} = 25.30$) and evaluated on 64,082 images across 4 validation subjects (Fold 3).

> [!IMPORTANT]
> **Validation Notice:** All metrics reported herein reflect performance on the **Official RT-BENE Validation Split (Fold 3)**. The dataset metadata does not contain an independent held-out test split. These results must not be represented as independent test results.

| Metric | Target Specification | Validation Result (Best Checkpoint) | Status |
| :--- | :--- | :--- | :--- |
| **Model Parameters** | Lightweight (< 150K) | **104,105 parameters** (406.7 KB) | **Optimal** |
| **Closed-Eye Recall (Sensitivity)** | > 75.0% | **93.36%** | **Exceeded** |
| **Open-Eye Specificity** | > 85.0% | **94.75%** | **High Specificity** |
| **Precision-Recall AUC (PR-AUC)** | — | **0.8883** | **Evaluated** |
| **ROC-AUC** | > 0.850 | **0.9888** | **Strong Separation** |
| **Balanced F1-Score (Closed Eye)** | — | **0.6496** | **Evaluated** |
| **Overall Validation Accuracy** | — | **94.67%** | **Evaluated** |
| **False Alarm Rate (1 - Specificity)** | < 15.0% | **5.25%** | **Low False Alarms** |
| **CPU Inference Latency** | < 10.0 ms | **2.32 ms** (>400 FPS on AMD Zen 3) | **Real-Time** |
| **Total Training Execution Time** | — | **43.9 minutes** (2633.4s) | **Efficient** |

---

## 2. Per-Epoch Training History

Selection criterion: **Best Validation PR-AUC** (marked with ★).

| Epoch | Train Loss | Val Loss | Val Acc | Precision (Closed) | Recall (Closed) | Specificity (Open) | F1 (Closed) | ROC-AUC | PR-AUC | Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.5308 | 0.4314 | 90.77% | 35.78% | 93.68% | 90.61% | 0.5178 | 0.9805 | 0.8399 ★ | 902.6s |
| 2 | 0.2577 | 0.3748 | 88.63% | 31.56% | 98.49% | 88.07% | 0.4780 | 0.9876 | 0.8164 | 426.9s |
| 3 | 0.1976 | 0.3465 | 95.44% | 53.98% | 92.74% | 95.59% | 0.6824 | 0.9892 | 0.8875 ★ | 431.6s |
| 4 | 0.1567 | 0.3703 | 94.67% | 49.80% | 93.36% | 94.75% | 0.6496 | 0.9888 | 0.8883 ★ | 397.8s |
| 5 | 0.1279 | 0.3665 | 95.47% | 54.10% | 93.95% | 95.55% | 0.6866 | 0.9883 | 0.8531 | 430.0s |

---

## 3. Confusion Matrix Breakdown (Best Validation Model)

Evaluated at standard decision threshold $\tau = 0.5$ on the 64,082 validation eye crops:

$$\begin{matrix}
& \textbf{Predicted Open (0)} & \textbf{Predicted Closed (1)} \\
\textbf{Actual Open (0)} & \text{TN} = 57,506 & \text{FP} = 3,188 \\
\textbf{Actual Closed (1)} & \text{FN} = 225 & \text{TP} = 3,163
\end{matrix}$$

- **True Negatives (TN):** 57,506 open eye crops correctly identified.
- **False Positives (FP):** 3,188 open eye crops incorrectly classified as closed (False Alarm Rate: 5.25%).
- **False Negatives (FN):** 225 closed eye crops missed (Missed Detection Rate: 6.64%).
- **True Positives (TP):** 3,163 closed eye / blink crops correctly detected.

---

## 4. Subject-Disjoint Split Integrity

- **Training Split (Folds 0, 1, 2):** 12 subjects (`s001, s002, s003, s004, s005, s007, s008, s009, s010, s012, s013, s014`)
  - Total Training Samples: 150,618 images (144,892 open, 5,726 closed).
- **Validation Split (Fold 3):** 4 subjects (`s000, s011, s015, s016`)
  - Total Validation Samples: 64,082 images (60,694 open, 3,388 closed).
- **Disjointness:** $\text{Training} \cap \text{Validation} = \emptyset$ (Strict zero biometric leakage).
- **Validation Hygiene:** Validation data was strictly un-augmented and evaluated under its natural class balance (~5.3% blinks in Fold 3).

---

## 5. Resource Utilisation Summary

- **Compute Device:** CPU (AMD Zen 3, 4 PyTorch OpenMP execution threads).
- **RAM Utilisation:** Memory consumption remained steady at ~6.7–6.8 GB out of 7.34 GB, avoiding OS paging.
- **Disk Footprint:**
  - Checkpoints: `best_model.pt` (1253.6 KB) and `latest_checkpoint.pt` (1254.4 KB).
  - Preserved free disk space on C: drive well above 3.0 GB safety threshold.

---

## 6. Remaining Limitations & Next Steps

1. **Safety Architecture Isolation:**
   - In accordance with milestone restrictions, the CNN model has **not** replaced the existing FaceMesh/EAR temporal risk engine.
   - The camera pipeline, EAR/MAR thresholds, simulated ESP32 hardware, and audio alerts remain strictly untouched.
2. **Real-World Limitation:**
   - High closed-eye recall on cropped eye images does not automatically imply zero false alarms in a driving vehicle where motion blur, severe sunglasses occlusions, or head turns occur.
3. **Next Milestone:**
   - Milestone 8 will evaluate ensemble / hybrid integration of the trained DriveEyeNet with FaceMesh EAR within the real-time camera pipeline.
