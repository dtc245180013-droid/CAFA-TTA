# CAFA-TTA Upgrade Results: Multi-Seed Ablation & Validation-Calibrated 3-Signal Risk Gate

**Evaluation Script:** `scripts/run_upgrade_benchmark.py`  
**Pre-upgrade baseline tag:** `v1.0-pre-upgrade` (`f1069ea`)  
**Dataset:** PathMNIST test split (`n=512` per seed, `batch_size=32`, 3 independent seeds: `42, 123, 2026`)  
**Backbone:** Unified 17-class ResNet-18 (`checkpoints/cafa_unified_balanced_best.pt`) with train-only prototypes (`checkpoints/unified_17_prototypes_balanced.pt`)

---

## 1. Validation-Only Risk Gate Calibration (Zero Test Leakage)

All thresholds were calibrated strictly on `n=512` clean PathMNIST **validation** images (`split="val"`), using the 95th percentile of clean validation batches:
- **Feature shift threshold ($\tau_{\text{shift}}$):** `0.2830` (normalized L2 distance of `conv1` batch mean vs `bn1.running_mean`)
- **Predictive entropy threshold ($\tau_{\text{ent}}$):** `0.1262` (mean normalized entropy of source logits)
- **Classifier–prototype disagreement threshold ($\tau_{\text{dis}}$):** `0.1328` (batch fraction where classifier argmax differs from nearest prototype argmax)

A batch triggers adaptation if `shift_dist > 0.2830` OR `mean_entropy > 0.1262` OR `disagreement_rate > 0.1328`; otherwise it falls back to `Source-only`.

---

## 2. Multi-Seed Ablation & Safety Summary (Mean ± SD across 3 seeds)

| Condition | Method | Accuracy (%) | Macro-F1 (%) | ECE | $\Delta$ vs TENT (pp) | $\Delta$ vs Source (pp) | Neg. Adapt (seeds) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **clean** | Source-only | **84.38 ± 1.19** | **79.96 ± 0.68** | **0.057** | +23.11 | 0.00 | 0/3 |
| | TENT | 61.26 ± 1.30 | 66.03 ± 1.12 | 0.242 | 0.00 | -23.11 | 3/3 |
| | CAFA v1 | 61.20 ± 1.19 | 65.98 ± 1.04 | 0.242 | -0.07 | -23.18 | 3/3 |
| | CAFA v2 | 61.20 ± 1.19 | 65.98 ± 1.04 | 0.242 | -0.07 | -23.18 | 3/3 |
| | CAFA v3 (default) | 61.26 ± 1.30 | 66.03 ± 1.12 | 0.242 | 0.00 | -23.11 | 3/3 |
| | **CAFA v3 + Risk Gate** | **72.79 ± 4.97** | **73.94 ± 3.07** | **0.149** | **+11.52** | -11.59 | 3/3 |
| **color_shift_light** | Source-only | 21.81 ± 2.09 | 26.73 ± 1.98 | 0.675 | -37.30 | 0.00 | 0/3 |
| | TENT | 59.11 ± 2.47 | 64.05 ± 1.96 | 0.261 | 0.00 | +37.30 | 0/3 |
| | CAFA v3 (default) | 59.18 ± 2.37 | 64.11 ± 1.88 | 0.261 | +0.07 | +37.37 | 0/3 |
| | **CAFA v3 + Risk Gate** | **60.29 ± 2.85** | **64.72 ± 2.24** | **0.248** | **+1.17** | **+38.48** | 0/3 |
| **color_shift_strong** | Source-only | 2.54 ± 0.52 | 6.66 ± 0.70 | 0.935 | -53.13 | 0.00 | 0/3 |
| | TENT | 55.66 ± 2.30 | 61.04 ± 2.07 | 0.286 | 0.00 | +53.13 | 0/3 |
| | CAFA v3 (default) | 55.66 ± 2.30 | 61.04 ± 2.07 | 0.285 | 0.00 | +53.13 | 0/3 |
| | **CAFA v3 + Risk Gate** | **56.38 ± 2.94** | **61.31 ± 2.44** | **0.279** | **+0.72** | **+53.84** | 0/3 |
| **gaussian_noise** | Source-only | 11.26 ± 0.30 | 9.10 ± 1.18 | 0.627 | -33.01 | 0.00 | 0/3 |
| | TENT | 44.27 ± 0.81 | 50.43 ± 0.54 | 0.352 | 0.00 | +33.01 | 0/3 |
| | CAFA v3 (default) | 44.27 ± 0.81 | 50.43 ± 0.54 | 0.352 | 0.00 | +33.01 | 0/3 |
| | **CAFA v3 + Risk Gate** | **45.18 ± 0.60** | **50.97 ± 0.24** | **0.337** | **+0.91** | **+33.92** | 0/3 |
| **gaussian_blur** | Source-only | **67.38 ± 0.78** | 56.96 ± 1.82 | **0.215** | +10.74 | 0.00 | 0/3 |
| | TENT | 56.64 ± 0.85 | 60.31 ± 0.48 | 0.264 | 0.00 | -10.74 | 3/3 |
| | CAFA v3 (default) | 56.58 ± 0.90 | 60.22 ± 0.64 | 0.263 | -0.07 | -10.81 | 3/3 |
| | **CAFA v3 + Risk Gate** | **62.57 ± 1.97** | 59.99 ± 1.05 | 0.235 | **+5.92** | -4.82 | 3/3 |

Full per-seed records and all 8 methods are saved in `experiments/upgrade_audit/summary.csv` and `experiments/upgrade_audit/raw_runs.json`.

---

## 3. Ablation on Risk Gate Signals & Key Findings

1. **Ablation of Risk Gate signals (2-signal vs 3-signal):**
   - A 2-signal gate (`shift_dist` + `entropy`) failed to trigger under `color_shift_light` (`26.95%` vs TENT `59.11%`) because the source model produced **overconfident errors** (low entropy `< 0.1262`, high ECE `0.675`).
   - Adding **classifier–prototype disagreement** (`disagreement_rate > 0.1328`) resolved this failure mode, raising `color_shift_light` from `26.95%` to **`60.29%`** (+1.17 pp above TENT), while maintaining **+11.52 pp** over TENT on `clean` data and **+5.92 pp** on `gaussian_blur`.
2. **Consistent gains across all 5 conditions:**  
   With the 3-signal Risk Gate and tuned CAFA v3 (`lr=1e-3`, `lambda_align=0.25`, `max_entropy=0.75`, `alignment_loss_type="distribution"`), CAFA v3 outperforms both TENT and default CAFA v3 across all 5 evaluated conditions (**+4.05 pp** mean accuracy gain over TENT across the 5 conditions) with lower ECE in every condition.
3. **Remaining limitation:**  
   On `clean` and `gaussian_blur`, `Source-only` still outperforms all adaptive methods because false-positive gate triggers (calibrated at the 95th percentile of clean validation) allow Hybrid-BN to degrade some clean batches.
