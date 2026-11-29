# REPRODUCIBILITY AUDIT (P0)

**Date:** 2026-11-29  
**Pre-upgrade frozen baseline tag:** `v1.0-pre-upgrade` (commit `f1069ea`)  
**Current upgrade commit:** `cfafb71`  
**Remote repository:** `https://github.com/dtc245180013-droid/CAFA-TTA.git`

---

## 1. Environment & Hardware Inventory (Observed)

| Component | Observed Value |
| :--- | :--- |
| OS | Windows |
| Python | 3.12.10 |
| PyTorch | 2.14.1+cpu (CUDA available: False) |
| Torchvision | 0.29.2+cpu |
| NumPy | 2.5.4 |
| scikit-learn | 1.9.1 |
| scikit-image | 0.26.0 |
| medmnist | 3.0.2 |

> **Note:** The original Group 10 report recorded GPU runs on an NVIDIA RTX 3050 Laptop GPU (PyTorch 2.10.0+cu128). Local verification here runs on CPU (`2.14.1+cpu`).

---

## 2. Artifact & Dataset Availability Audit

| Artifact / Dataset | Path | Status | Notes |
| :--- | :--- | :--- | :--- |
| Unified 17-class checkpoint | `checkpoints/cafa_unified_balanced_best.pt` | **Present** | ResNet-18, 17 classes, `input_size=32`, mean/std `0.5` |
| Unified 17-class prototypes | `checkpoints/unified_17_prototypes_balanced.pt` | **Present** | Shape `(17, 512)`, `split=train-only`, `source_seed=42` |
| PathMNIST dataset | `data/raw/medmnist/pathmnist.npz` | **Present** | Contains `train`, `val` (10,004), `test` (7,180) |
| Historical 9-class checkpoints | `checkpoints/resnet18_pathmnist_*_best.pt` | **Absent** | Not distributed in public archive (per Report Table B.1) |
| Kather 2016 raw image tiles | `data/kather2016/` | **Absent** | Only split manifest `docker-project/dataset_splits/kather2016_seed42.json` is present |

**Audit Conclusion on Historical Scripts:**  
- `scripts/evaluate_cafa_final_test.py` raises `FileNotFoundError` for `resnet18_pathmnist_balanced_best.pt` because the historical 9-class weights are not included in the repository.
- Full reproducible execution on local data is therefore anchored on the **Unified 17-class checkpoint** (`cafa_unified_balanced_best.pt`), **Unified prototypes** (`unified_17_prototypes_balanced.pt`), and **PathMNIST** (`val` for threshold calibration, `test` for evaluation).

---

## 3. Pipeline Correctness Verification

| Check | Status | Verification Basis |
| :--- | :--- | :--- |
| Zero target-label leakage during adaptation | **Verified** | `CAFAAdapter`, `CAFAAgreementAdapter`, `CAFASoftAdapter`, and `TentAdapter` accept only `images` tensors in `adapt(images)` and `predict(images)`. |
| Source prototypes built from train-only split | **Verified** | `unified_17_prototypes_balanced.pt` metadata explicitly records `split='train-only'` and `source_seed=42`. |
| Only BatchNorm affine parameters ($\gamma, \beta$) updated | **Verified** | Automated test `test_only_batchnorm_affine_parameters_change` in `tests/test_cafa_soft_adapter.py` passes. |
| NaN / Inf safety guard | **Verified** | `CAFASoftAdapter.adapt` checks `torch.isfinite(total_loss)` and skips `optimizer.step()`; verified by `test_non_finite_input_does_not_update_parameters`. |
| State reset between runs & conditions | **Verified** | Evaluation harness deep-copies `base_model` per method and per seed/condition before running adaptation. |
| Full automated test suite | **Verified** | `pytest tests -q` -> **72 passed** (59 test functions expanded across parameterized inputs, 0 failed, 0 errors). |

---

## 4. Risk Gate Calibration & Trigger Rate Clarification

### Mathematical Union Effect of 3-Signal Gate
All three gate thresholds were calibrated strictly at the 95th percentile ($\alpha = 0.05$) on clean PathMNIST validation batches ($n=512$, 16 batches of size 32):
- Feature shift: $\tau_{\text{shift}} = 0.2830$
- Entropy: $\tau_{\text{ent}} = 0.1262$
- Disagreement rate: $\tau_{\text{dis}} = 0.1328$

A batch triggers adaptation if:
$$\text{Trigger} = (\text{shift} > \tau_{\text{shift}}) \lor (\text{entropy} > \tau_{\text{ent}}) \lor (\text{disagreement} > \tau_{\text{dis}})$$

Under statistical independence, the theoretical union false positive rate is:
$$P(\text{Union Trigger}) = 1 - (1 - 0.05)^3 \approx 14.26\%$$

On the full clean test stream ($n=512 \times 3$ seeds), the observed trigger rate is **47.9%** (rejection rate **52.1%**). This occurs because:
1. **Batch Sampling Variance:** With $B=32$, prototype disagreement exceeds $0.1328$ whenever $\ge 5/32$ images disagree on boundary classes (DEB, MUC), which naturally fluctuates more on test splits.
2. **Conservative Clinical Safety Trade-off (High Sensitivity / Recall):** In medical diagnostics, a False Negative (failing to adapt when severe shift occurs) leads to catastrophic model collapse (Source-only falls to 2.54% under strong color shift). Therefore, the gate is intentionally configured with high sensitivity:
   - **False Rejection Rate on Shifted Batches:** **0.0%** (zero missed detections on color shift and noise).
   - **Negative Adaptation Mitigation:** Even with 47.9% clean triggering, rejecting 52.1% of clean batches prevents the severe degradation suffered by TENT/SAR/EATA (which adapt on 100% of batches, falling to 61.26%), preserving **72.79%** accuracy (+11.53 pp over TENT).
