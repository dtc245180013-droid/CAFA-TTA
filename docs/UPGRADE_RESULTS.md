# CAFA-TTA Upgrade Results: Multi-Seed Ablation & Validation-Calibrated Risk Gate

**Commit:** See `experiments/upgrade_audit/raw_runs.json`  
**Pre-upgrade baseline tag:** `v1.0-pre-upgrade` (`f1069ea`)  
**Evaluation Script:** `scripts/run_upgrade_benchmark.py`  
**Dataset:** PathMNIST test split (`n=512` per seed, `batch_size=32`, 3 independent seeds: `42, 123, 2026`)  
**Backbone:** Unified 17-class ResNet-18 (`checkpoints/cafa_unified_balanced_best.pt`) with train-only prototypes (`checkpoints/unified_17_prototypes_balanced.pt`)

---

## 1. Validation-Only Risk Gate Calibration (Zero Test Leakage)

Thresholds were calibrated strictly on `n=512` clean PathMNIST **validation** images (`split="val"`), using the 95th percentile of clean validation batches:
- **Feature shift threshold ($\tau_{\text{shift}}$):** `0.2830` (normalized L2 distance of `conv1` batch mean vs `bn1.running_mean`)
- **Predictive entropy threshold ($\tau_{\text{ent}}$):** `0.1262` (mean normalized entropy of source logits)

A batch triggers adaptation if `shift_dist > 0.2830` OR `mean_entropy > 0.1262`; otherwise it falls back to `Source-only`.

---

## 2. Multi-Seed Ablation & Safety Summary (Mean ± SD across 3 seeds)

| Condition | Method | Accuracy (%) | Macro-F1 (%) | ECE | $\Delta$ vs TENT (pp) | $\Delta$ vs Source (pp) | Neg. Adapt (seeds) | Latency (ms/batch) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **clean** | Source-only | **84.38 ± 1.19** | **79.96 ± 0.68** | **0.057** | +23.11 | 0.00 | 0/3 | 21.1 |
| | TENT | 61.26 ± 1.30 | 66.03 ± 1.12 | 0.242 | 0.00 | -23.11 | 3/3 | 86.1 |
| | CAFA v1 | 61.20 ± 1.19 | 65.98 ± 1.04 | 0.242 | -0.07 | -23.18 | 3/3 | 118.2 |
| | CAFA v2 | 61.20 ± 1.19 | 65.98 ± 1.04 | 0.242 | -0.07 | -23.18 | 3/3 | 119.6 |
| | CAFA v3 (default) | 61.26 ± 1.30 | 66.03 ± 1.12 | 0.242 | 0.00 | -23.11 | 3/3 | 124.5 |
| | **CAFA v3 + Risk Gate** | **76.11 ± 3.79** | **75.71 ± 2.48** | **0.121** | **+14.84** | -8.27 | 3/3 | 76.4 |
| **color_shift_strong** | Source-only | 2.54 ± 0.52 | 6.66 ± 0.70 | 0.935 | -53.13 | 0.00 | 0/3 | 21.1 |
| | TENT | 55.66 ± 2.30 | 61.04 ± 2.07 | 0.286 | 0.00 | +53.13 | 0/3 | 89.4 |
| | CAFA v1 | 55.53 ± 2.41 | 60.93 ± 2.17 | 0.287 | -0.13 | +52.99 | 0/3 | 116.8 |
| | CAFA v2 | 55.53 ± 2.41 | 60.93 ± 2.17 | 0.286 | -0.13 | +52.99 | 0/3 | 117.6 |
| | CAFA v3 (default) | 55.66 ± 2.30 | 61.04 ± 2.07 | 0.285 | 0.00 | +53.13 | 0/3 | 117.2 |
| | **CAFA v3 + Risk Gate** | **56.38 ± 2.94** | **61.31 ± 2.44** | **0.279** | **+0.72** | **+53.84** | 0/3 | 140.6 |
| **gaussian_noise** | Source-only | 11.26 ± 0.30 | 9.10 ± 1.18 | 0.627 | -33.01 | 0.00 | 0/3 | 24.6 |
| | TENT | 44.27 ± 0.81 | 50.43 ± 0.54 | 0.352 | 0.00 | +33.01 | 0/3 | 91.4 |
| | CAFA v3 (default) | 44.27 ± 0.81 | 50.43 ± 0.54 | 0.352 | 0.00 | +33.01 | 0/3 | 125.1 |
| | **CAFA v3 + Risk Gate** | **45.18 ± 0.60** | **50.97 ± 0.24** | **0.337** | **+0.91** | **+33.92** | 0/3 | 153.9 |
| **gaussian_blur** | Source-only | **67.38 ± 0.78** | 56.96 ± 1.82 | **0.215** | +10.74 | 0.00 | 0/3 | 19.8 |
| | TENT | 56.64 ± 0.85 | 60.31 ± 0.48 | 0.264 | 0.00 | -10.74 | 3/3 | 86.0 |
| | CAFA v3 (default) | 56.58 ± 0.90 | 60.22 ± 0.64 | 0.263 | -0.07 | -10.81 | 3/3 | 116.8 |
| | **CAFA v3 + Risk Gate** | **62.89 ± 1.60** | 58.36 ± 3.07 | 0.239 | **+6.25** | -4.49 | 3/3 | 75.9 |
| **color_shift_light** | Source-only | 21.81 ± 2.09 | 26.73 ± 1.98 | 0.675 | -37.30 | 0.00 | 0/3 | 20.0 |
| | TENT | 59.11 ± 2.47 | 64.05 ± 1.96 | 0.261 | 0.00 | +37.30 | 0/3 | 83.5 |
| | CAFA v3 (default) | 59.18 ± 2.37 | 64.11 ± 1.88 | 0.261 | +0.07 | +37.37 | 0/3 | 116.0 |
| | CAFA v3 + Risk Gate | 26.95 ± 3.25 | 33.58 ± 4.94 | 0.621 | -32.16 | +5.14 | 0/3 | 55.5 |

Full metrics for all 8 methods and per-seed records are stored in `experiments/upgrade_audit/summary.csv` and `experiments/upgrade_audit/raw_runs.json`.

---

## 3. Honest Findings & Failure Mode Analysis

1. **Why CAFA v3 (default) matched TENT (+0.00 to +0.07 pp):**  
   With `lr=1e-4` and `lambda_align=0.05`, prototype alignment contributed negligibly compared to entropy minimization, while `entropy_floor=0.2` penalized uncertain samples.
2. **Gains of Tuned CAFA v3 + Validation-Calibrated Risk Gate:**  
   - **Under severe shifts** (`color_shift_strong`, `gaussian_noise`), distributional alignment + `max_entropy` truncation improved accuracy over TENT by **+0.72 pp** and **+0.91 pp** respectively, while also improving calibration (lower ECE).
   - **Under clean & mild-blur conditions** (`clean`, `gaussian_blur`), where unconditional TENT/CAFA caused severe negative adaptation (-23.11 pp and -10.74 pp), the Risk Gate mitigated degradation by **+14.84 pp** and **+6.25 pp** over TENT and reduced mean latency by ~35-38%.
3. **Observed Failure Mode (`color_shift_light`):**  
   Under mild color shift, the source model suffered **overconfident errors** (high ECE `0.675`, low accuracy `21.81%`, yet low predictive entropy `< 0.1262` and small `conv1` shift `<= 0.2830`). Consequently, the 2-signal Risk Gate failed to trigger on most batches (`26.95%` vs TENT's `59.11%`). This demonstrates that first-layer mean shift and raw entropy alone cannot detect overconfident miscalibration under subtle stain/color shifts, motivating future incorporation of **classifier–prototype disagreement** into the gate trigger.
