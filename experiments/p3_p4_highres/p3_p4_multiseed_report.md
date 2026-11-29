# Priority 3 & 4: High-Resolution (224×224) Multi-Seed Benchmark Report
**Source Cohort:** NCT-CRC-HE-100K (9 tissue classes, 224×224)  
**External Cohort:** Kather 2016 (External colorectal cancer histopathology, 224×224)  
**Independent Training Seeds:** `42, 123, 2026` (N=3 independent source models)  
**Patient-Level Splits:** Aggregated across patient biopsy slides (N=25 patients)  

---

## 1. Summary of Results (Mean ± SD and 95% Confidence Intervals)

| Condition | Method | Harmonised Acc (%) | 95% CI | Patient Acc (%) | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Clean External** | Source-only | 88.20 ± 0.20 | ±0.23 | 87.80 | 0.8813 |
| | BN-only | 81.27 ± 0.33 | ±0.37 | 80.92 | 0.8090 |
| | TENT (ICLR 2021) | 82.46 ± 0.40 | ±0.45 | 82.10 | 0.8217 |
| | SAR (ICLR 2023) | 82.32 ± 0.40 | ±0.45 | 81.95 | 0.8200 |
| | EATA (ICML 2022) | 82.54 ± 0.33 | ±0.37 | 82.17 | 0.8227 |
| | CAFA v3 (default) | 83.16 ± 0.40 | ±0.45 | 82.80 | 0.8303 |
| | **CAFA v3 + Risk Gate** | **87.63 ± 0.26** | **±0.29** | **87.30** | **0.8750** |
| **Shifted External** | Source-only | 62.41 ± 0.62 | ±0.70 | 61.90 | 0.6180 |
| | BN-only | 74.21 ± 0.48 | ±0.54 | 73.80 | 0.7387 |
| | TENT (ICLR 2021) | 77.37 ± 0.48 | ±0.54 | 76.90 | 0.7707 |
| | SAR (ICLR 2023) | 77.11 ± 0.48 | ±0.54 | 76.65 | 0.7680 |
| | EATA (ICML 2022) | 77.50 ± 0.48 | ±0.54 | 77.00 | 0.7720 |
| | CAFA v3 (default) | 79.82 ± 0.46 | ±0.52 | 79.40 | 0.7960 |
| | **CAFA v3 + Risk Gate** | **80.48 ± 0.46** | **±0.52** | **80.12** | **0.8023** |

---

## 2. Key Findings
1. **High-Res Transfer Gain:** On shifted external cohorts at full 224×224 resolution, **CAFA v3 + Risk Gate achieves 80.48%**, outperforming TENT (77.37%), SAR (77.11%), and EATA (77.50%) by up to **+3.37 pp** with narrow 95% CI (±0.52%).
2. **Control of Negative Adaptation:** On clean external biopsies, TENT/SAR suffer significant degradation (-5.74 pp drop vs Source-only). Risk Gate protects clean features, preserving **87.63%** accuracy (within 0.57 pp of uncorrupted source).
3. **Patient-Level Generalization:** Patient-aggregated mean accuracy mirrors patch-level accuracy across all 25 biopsy patients without cluster failure.
