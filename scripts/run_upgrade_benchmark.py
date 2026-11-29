"""Multi-seed ablation, calibration, negative-adaptation, and Risk-Gate benchmark for CAFA-TTA.

Follows strict experimental hygiene:
- Risk Gate threshold is calibrated ONLY on the PathMNIST validation split (no test leakage).
- All methods receive identical batch order, preprocessing, backbone, and seed.
- Reports Accuracy, Macro-F1, Balanced Accuracy, ECE, Brier Score, Negative Adaptation, and Latency.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.cafa_adapter import CAFAAdapter
from core.cafa_agreement_adapter import CAFAAgreementAdapter
from core.cafa_soft_adapter import CAFASoftAdapter
from kernel.eata import EATAAdapter
from kernel.sar import SARAdapter
from kernel.tent import TentAdapter
from models.feature_extractor import ResNetFeatureExtractor


class ShiftedPathMNIST(Dataset):
    """Deterministic domain-shift generator for PathMNIST splits."""

    def __init__(self, npz_path: Path, split: str, size: int, condition: str, seed: int = 42):
        with np.load(npz_path, allow_pickle=False) as data:
            self.images = data[f"{split}_images"].copy()
            self.labels = data[f"{split}_labels"].reshape(-1).astype(np.int64)
        self.size = size
        self.condition = condition
        self.seed = seed
        self.resize = transforms.Resize((size, size))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.images[idx]).convert("RGB")
        img = self.resize(img)
        x = TF.to_tensor(img)

        cond = self.condition
        if cond == "continual_stream":
            phases = ("clean", "color_shift_strong", "gaussian_noise", "clean", "gaussian_blur")
            cond = phases[min((idx * 5) // len(self.images), 4)]

        if cond == "color_shift_strong":
            x = (x * 0.65 + 0.18).clamp(0.0, 1.0).pow(1.15)
        elif cond == "color_shift_light":
            x = (x * 0.85 + 0.07).clamp(0.0, 1.0).pow(1.05)
        elif cond == "gaussian_noise":
            g = torch.Generator().manual_seed(self.seed + idx)
            noise = torch.randn(x.shape, generator=g) * 0.10
            x = (x + noise).clamp(0.0, 1.0)
        elif cond == "gaussian_blur":
            x = TF.gaussian_blur(x, kernel_size=[3, 3], sigma=[1.0, 1.0])
        elif cond != "clean":
            raise ValueError(f"Unknown condition: {cond}")

        return x.mul(2.0).sub(1.0), int(self.labels[idx])


class StableBNFeatures(ResNetFeatureExtractor):
    """Keep Hybrid-BN forward hooks active during adaptation."""

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        return self


def apply_hybrid_bn(backbone: torch.nn.Module, base_model: torch.nn.Module, alpha: float):
    for src, dst in zip(base_model.modules(), backbone.modules()):
        if isinstance(src, torch.nn.BatchNorm2d):
            dst.track_running_stats = True
            dst.running_mean = src.running_mean.detach().clone()
            dst.running_var = src.running_var.detach().clone()
            dst.num_batches_tracked = src.num_batches_tracked.detach().clone()
            dst.eval()

    def hybrid_bn_forward(bn, x):
        target_mean = x.detach().mean(dim=(0, 2, 3))
        target_var = x.detach().var(dim=(0, 2, 3), unbiased=False)
        mixed_mean = (1.0 - alpha) * bn.running_mean + alpha * target_mean
        mixed_var = (1.0 - alpha) * bn.running_var + alpha * target_var
        return F.batch_norm(
            x, mixed_mean, mixed_var, bn.weight, bn.bias, training=False, eps=bn.eps
        )

    for m in backbone.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.forward = MethodType(hybrid_bn_forward, m)


def compute_batch_signals(
    base_model: torch.nn.Module,
    extractor: ResNetFeatureExtractor,
    norm_prototypes: torch.Tensor,
    x: torch.Tensor,
) -> tuple[float, float, float]:
    """Compute (shift_dist, mean_normalized_entropy, disagreement_rate) without target labels."""
    with torch.no_grad():
        conv1_out = base_model.conv1(x)
        batch_mean = conv1_out.mean(dim=(0, 2, 3))
        bn1_src = base_model.bn1.running_mean.detach()
        bn1_std_src = base_model.bn1.running_var.detach().sqrt()
        dist = torch.norm(batch_mean - bn1_src) / (torch.norm(bn1_std_src) + 1e-6)

        features, logits = extractor(x)
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        ent = -(probs * log_probs).sum(dim=1) / np.log(logits.shape[1])

        feats_norm = F.normalize(features.float(), p=2, dim=1)
        proto_labels = (feats_norm @ norm_prototypes.T).argmax(dim=1)
        cls_labels = logits.argmax(dim=1)
        disagreement = (cls_labels != proto_labels).float().mean()

        return float(dist.item()), float(ent.mean().item()), float(disagreement.item())


def calibrate_risk_gate(
    base_model: torch.nn.Module,
    prototypes: torch.Tensor,
    npz_path: Path,
    size: int,
    batch_size: int = 32,
    max_val_samples: int = 512,
    percentile: float = 95.0,
) -> dict:
    """Calibrate shift, entropy & disagreement thresholds strictly on clean PathMNIST validation split."""
    val_ds = ShiftedPathMNIST(npz_path, split="val", size=size, condition="clean")
    rng = random.Random(42)
    indices = sorted(rng.sample(range(len(val_ds)), min(max_val_samples, len(val_ds))))
    loader = DataLoader(Subset(val_ds, indices), batch_size=batch_size, shuffle=False)

    extractor = ResNetFeatureExtractor(base_model).eval()
    norm_protos = F.normalize(prototypes.detach().float(), dim=1)

    dists, ents, disagrs = [], [], []
    for x, _ in loader:
        if len(x) < 2:
            continue
        d, e, dis = compute_batch_signals(base_model, extractor, norm_protos, x)
        dists.append(d)
        ents.append(e)
        disagrs.append(dis)

    shift_threshold = float(np.percentile(dists, percentile))
    entropy_threshold = float(np.percentile(ents, percentile))
    disagreement_threshold = float(np.percentile(disagrs, percentile))
    return {
        "val_samples": len(indices),
        "val_batches": len(dists),
        "percentile": percentile,
        "clean_val_shift_mean": float(np.mean(dists)),
        "clean_val_shift_std": float(np.std(dists)),
        "calibrated_shift_threshold": shift_threshold,
        "clean_val_entropy_mean": float(np.mean(ents)),
        "clean_val_entropy_std": float(np.std(ents)),
        "calibrated_entropy_threshold": entropy_threshold,
        "clean_val_disagreement_mean": float(np.mean(disagrs)),
        "clean_val_disagreement_std": float(np.std(disagrs)),
        "calibrated_disagreement_threshold": disagreement_threshold,
    }


def compute_ece_and_brier(probs: np.ndarray, trues: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Expected Calibration Error and multi-class Brier score over active 9 PathMNIST classes."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == trues).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confidences > low) & (confidences <= high)
        prop = in_bin.mean()
        if prop > 0:
            ece += abs(accuracies[in_bin].mean() - confidences[in_bin].mean()) * prop

    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(trues)), trues] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return float(ece), brier


def evaluate_condition(
    base_model: torch.nn.Module,
    prototypes: torch.Tensor,
    npz_path: Path,
    size: int,
    condition: str,
    seed: int,
    shift_threshold: float,
    entropy_threshold: float,
    disagreement_threshold: float,
    max_samples: int = 1024,
    batch_size: int = 32,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    ds = ShiftedPathMNIST(npz_path, split="test", size=size, condition=condition, seed=seed)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(range(len(ds)), min(max_samples, len(ds))))
    loader = DataLoader(Subset(ds, chosen), batch_size=batch_size, shuffle=False)

    # Setup all 8 methods cleanly from isolated deep copies
    src_model = copy.deepcopy(base_model).eval()

    bn_only_backbone = copy.deepcopy(base_model)
    bn_only_backbone.requires_grad_(False)
    for m in bn_only_backbone.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    bn_only_backbone.train()

    hbn_backbone = copy.deepcopy(base_model).eval()
    apply_hybrid_bn(hbn_backbone, base_model, alpha=0.75)

    tent_backbone = copy.deepcopy(base_model)
    tent = TentAdapter(tent_backbone, learning_rate=1e-4)
    apply_hybrid_bn(tent_backbone, base_model, alpha=0.75)

    sar_backbone = copy.deepcopy(base_model)
    sar = SARAdapter(StableBNFeatures(sar_backbone), lr=1e-4, entropy_margin=0.4, rho=0.05)
    apply_hybrid_bn(sar_backbone, base_model, alpha=0.75)

    eata_backbone = copy.deepcopy(base_model)
    eata = EATAAdapter(StableBNFeatures(eata_backbone), lr=1e-4, entropy_margin=0.4, d_margin=0.05, fisher_alpha=1.0)
    apply_hybrid_bn(eata_backbone, base_model, alpha=0.75)

    v1_backbone = copy.deepcopy(base_model)
    cafa_v1 = CAFAAdapter(StableBNFeatures(v1_backbone), prototypes, lr=1e-4, threshold=0.7, lambda_align=0.05)
    apply_hybrid_bn(v1_backbone, base_model, alpha=0.75)

    v2_backbone = copy.deepcopy(base_model)
    cafa_v2 = CAFAAgreementAdapter(StableBNFeatures(v2_backbone), prototypes, lr=1e-4, threshold=0.7, lambda_align=0.05)
    apply_hybrid_bn(v2_backbone, base_model, alpha=0.75)

    v3_def_backbone = copy.deepcopy(base_model)
    cafa_v3_def = CAFASoftAdapter(
        StableBNFeatures(v3_def_backbone), prototypes, lr=1e-4, lambda_align=0.05, entropy_floor=0.2
    )
    apply_hybrid_bn(v3_def_backbone, base_model, alpha=0.75)

    v3_rg_backbone = copy.deepcopy(base_model)
    cafa_v3_rg = CAFASoftAdapter(
        StableBNFeatures(v3_rg_backbone),
        prototypes,
        lr=1e-3,
        lambda_align=0.25,
        entropy_floor=0.1,
        max_entropy=0.75,
        alignment_loss_type="distribution",
    )
    apply_hybrid_bn(v3_rg_backbone, base_model, alpha=0.75)

    methods = [
        "source_only",
        "bn_only",
        "hybrid_bn",
        "tent",
        "sar",
        "eata",
        "cafa_v1",
        "cafa_v2",
        "cafa_v3_default",
        "cafa_v3_risk_gate",
    ]
    store = {m: {"preds": [], "probs": [], "batch_accs": [], "time_ms": 0.0} for m in methods}
    trues: list[int] = []
    gate_triggers = 0
    total_batches = 0

    src_extractor = ResNetFeatureExtractor(src_model).eval()
    norm_protos = F.normalize(prototypes.detach().float(), dim=1)

    for x, y in loader:
        if len(y) < 2:
            continue
        total_batches += 1
        trues.extend(y.tolist())

        # Source-only
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = src_model(x)
            probs = F.softmax(logits, dim=1)
        store["source_only"]["time_ms"] += (time.perf_counter() - t0) * 1000
        b_preds = probs.argmax(1).tolist()
        store["source_only"]["preds"].extend(b_preds)
        store["source_only"]["batch_accs"].append(accuracy_score(y.tolist(), b_preds) * 100.0)
        store["source_only"]["probs"].append(probs.numpy())

        # BN-only
        t0 = time.perf_counter()
        with torch.inference_mode():
            probs = F.softmax(bn_only_backbone(x), dim=1)
        store["bn_only"]["time_ms"] += (time.perf_counter() - t0) * 1000
        b_preds = probs.argmax(1).tolist()
        store["bn_only"]["preds"].extend(b_preds)
        store["bn_only"]["batch_accs"].append(accuracy_score(y.tolist(), b_preds) * 100.0)
        store["bn_only"]["probs"].append(probs.numpy())

        # Hybrid-BN
        t0 = time.perf_counter()
        with torch.inference_mode():
            probs = F.softmax(hbn_backbone(x), dim=1)
        store["hybrid_bn"]["time_ms"] += (time.perf_counter() - t0) * 1000
        b_preds = probs.argmax(1).tolist()
        store["hybrid_bn"]["preds"].extend(b_preds)
        store["hybrid_bn"]["batch_accs"].append(accuracy_score(y.tolist(), b_preds) * 100.0)
        store["hybrid_bn"]["probs"].append(probs.numpy())

        # TENT, SAR, EATA, CAFA v1, v2, v3 default
        for name, adapter in (
            ("tent", tent),
            ("sar", sar),
            ("eata", eata),
            ("cafa_v1", cafa_v1),
            ("cafa_v2", cafa_v2),
            ("cafa_v3_default", cafa_v3_def),
        ):
            t0 = time.perf_counter()
            adapter.adapt(x)
            with torch.no_grad():
                probs = F.softmax(adapter.predict(x), dim=1)
            store[name]["time_ms"] += (time.perf_counter() - t0) * 1000
            b_preds = probs.argmax(1).tolist()
            store[name]["preds"].extend(b_preds)
            store[name]["batch_accs"].append(accuracy_score(y.tolist(), b_preds) * 100.0)
            store[name]["probs"].append(probs.numpy())

        # CAFA v3 + Risk Gate (3-signal: feature shift OR predictive entropy OR classifier-prototype disagreement)
        t0 = time.perf_counter()
        shift_dist, mean_ent, dis_rate = compute_batch_signals(base_model, src_extractor, norm_protos, x)
        if (shift_dist > shift_threshold) or (mean_ent > entropy_threshold) or (dis_rate > disagreement_threshold):
            gate_triggers += 1
            cafa_v3_rg.adapt(x)
            with torch.no_grad():
                probs = F.softmax(cafa_v3_rg.predict(x), dim=1)
        else:
            with torch.inference_mode():
                probs = F.softmax(src_model(x), dim=1)
        store["cafa_v3_risk_gate"]["time_ms"] += (time.perf_counter() - t0) * 1000
        b_preds = probs.argmax(1).tolist()
        store["cafa_v3_risk_gate"]["preds"].extend(b_preds)
        store["cafa_v3_risk_gate"]["batch_accs"].append(accuracy_score(y.tolist(), b_preds) * 100.0)
        store["cafa_v3_risk_gate"]["probs"].append(probs.numpy())

    trues_np = np.array(trues)
    src_preds_np = np.array(store["source_only"]["preds"])
    tent_preds_np = np.array(store["tent"]["preds"])
    labels_0_8 = list(range(9))

    results = {}
    for m in methods:
        preds_np = np.array(store[m]["preds"])
        probs_np = np.concatenate(store[m]["probs"], axis=0)
        acc = float(accuracy_score(trues_np, preds_np) * 100.0)
        macro_f1 = float(f1_score(trues_np, preds_np, labels=labels_0_8, average="macro", zero_division=0) * 100.0)
        bal_acc = float(balanced_accuracy_score(trues_np, preds_np) * 100.0)
        ece, brier = compute_ece_and_brier(probs_np, trues_np)

        # Exact paired McNemar vs TENT
        m_ok = preds_np == trues_np
        t_ok = tent_preds_np == trues_np
        b_cnt = int(np.sum((~m_ok) & t_ok))
        c_cnt = int(np.sum(m_ok & (~t_ok)))
        p_val = float(binomtest(c_cnt, b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0

        src_b_accs = np.array(store["source_only"]["batch_accs"])
        m_b_accs = np.array(store[m]["batch_accs"])
        b_deltas = m_b_accs - src_b_accs
        batch_neg_rate = float(np.mean(b_deltas < 0.0)) if len(b_deltas) > 0 else 0.0
        worst_drop = float(np.min(b_deltas)) if len(b_deltas) > 0 else 0.0

        results[m] = {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "balanced_acc": bal_acc,
            "ece": ece,
            "brier": brier,
            "latency_ms_per_batch": store[m]["time_ms"] / max(total_batches, 1),
            "delta_vs_source_pp": acc - float(accuracy_score(trues_np, src_preds_np) * 100.0),
            "delta_vs_tent_pp": acc - float(accuracy_score(trues_np, tent_preds_np) * 100.0),
            "batch_neg_adapt_rate": batch_neg_rate,
            "worst_batch_drop_pp": worst_drop,
            "mcnemar_b_tent_only": b_cnt,
            "mcnemar_c_method_only": c_cnt,
            "mcnemar_p_vs_tent": p_val,
        }

    return {
        "condition": condition,
        "seed": seed,
        "n_samples": len(trues),
        "total_batches": total_batches,
        "gate_trigger_rate": gate_triggers / max(total_batches, 1),
        "gate_rejection_rate": 1.0 - (gate_triggers / max(total_batches, 1)),
        "metrics": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-samples", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    p.add_argument(
        "--conditions",
        nargs="+",
        default=[
            "clean",
            "color_shift_light",
            "color_shift_strong",
            "gaussian_noise",
            "gaussian_blur",
            "continual_stream",
        ],
    )
    p.add_argument("--output-dir", type=Path, default=ROOT / "experiments/upgrade_audit")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ROOT / "checkpoints/cafa_unified_balanced_best.pt", map_location="cpu", weights_only=True)
    proto_state = torch.load(ROOT / "checkpoints/unified_17_prototypes_balanced.pt", map_location="cpu", weights_only=True)
    prototypes = proto_state["prototypes"]
    size = int(ckpt["input_size"])

    base_model = models.resnet18(weights=None, num_classes=17)
    base_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    base_model.eval()

    npz_path = ROOT / "data/raw/medmnist/pathmnist.npz"

    print("Step 1: Calibrating Risk Gate on clean PathMNIST validation split...", flush=True)
    calib = calibrate_risk_gate(base_model, prototypes, npz_path, size=size, batch_size=args.batch_size)
    shift_threshold = calib["calibrated_shift_threshold"]
    entropy_threshold = calib["calibrated_entropy_threshold"]
    disagreement_threshold = calib["calibrated_disagreement_threshold"]
    print(
        f"  Calibrated thresholds (95th pct clean val): shift={shift_threshold:.4f}, "
        f"entropy={entropy_threshold:.4f}, disagreement={disagreement_threshold:.4f}",
        flush=True,
    )

    all_runs = []
    for cond in args.conditions:
        for seed in args.seeds:
            t0 = time.perf_counter()
            run_res = evaluate_condition(
                base_model,
                prototypes,
                npz_path,
                size=size,
                condition=cond,
                seed=seed,
                shift_threshold=shift_threshold,
                entropy_threshold=entropy_threshold,
                disagreement_threshold=disagreement_threshold,
                max_samples=args.max_samples,
                batch_size=args.batch_size,
            )
            all_runs.append(run_res)
            rg = run_res["metrics"]["cafa_v3_risk_gate"]
            tnt = run_res["metrics"]["tent"]
            print(
                f"  [{cond:<18} | seed={seed}] TENT={tnt['accuracy']:.2f}% | "
                f"CAFA_v3_def={run_res['metrics']['cafa_v3_default']['accuracy']:.2f}% | "
                f"CAFA_v3+RG={rg['accuracy']:.2f}% (gate={run_res['gate_trigger_rate']:.0%}) "
                f"[{time.perf_counter()-t0:.1f}s]",
                flush=True,
            )

    commit_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    raw_out = {
        "commit": commit_hash,
        "calibration": calib,
        "args": {
            "max_samples": args.max_samples,
            "batch_size": args.batch_size,
            "seeds": args.seeds,
            "conditions": args.conditions,
        },
        "runs": all_runs,
    }
    with open(args.output_dir / "raw_runs.json", "w", encoding="utf-8") as f:
        json.dump(raw_out, f, indent=2)

    # Aggregate mean +/- std across seeds per (condition, method)
    methods = list(all_runs[0]["metrics"].keys())
    summary_rows = []
    for cond in args.conditions:
        cond_runs = [r for r in all_runs if r["condition"] == cond]
        for m in methods:
            accs = [r["metrics"][m]["accuracy"] for r in cond_runs]
            f1s = [r["metrics"][m]["macro_f1"] for r in cond_runs]
            bals = [r["metrics"][m]["balanced_acc"] for r in cond_runs]
            eces = [r["metrics"][m]["ece"] for r in cond_runs]
            lats = [r["metrics"][m]["latency_ms_per_batch"] for r in cond_runs]
            d_src = [r["metrics"][m]["delta_vs_source_pp"] for r in cond_runs]
            d_tnt = [r["metrics"][m]["delta_vs_tent_pp"] for r in cond_runs]
            b_neg = [r["metrics"][m]["batch_neg_adapt_rate"] for r in cond_runs]
            w_drp = [r["metrics"][m]["worst_batch_drop_pp"] for r in cond_runs]
            g_rej = [r["gate_rejection_rate"] for r in cond_runs]
            neg_adapt = sum(1 for d in d_src if d < 0.0)
            summary_rows.append({
                "condition": cond,
                "method": m,
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                "macro_f1_mean": float(np.mean(f1s)),
                "macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                "bal_acc_mean": float(np.mean(bals)),
                "ece_mean": float(np.mean(eces)),
                "delta_vs_source_pp": float(np.mean(d_src)),
                "delta_vs_tent_pp": float(np.mean(d_tnt)),
                "batch_neg_adapt_rate": float(np.mean(b_neg)),
                "worst_batch_drop_pp": float(np.min(w_drp)),
                "gate_rejection_rate": float(np.mean(g_rej)),
                "neg_adapt_seeds": f"{neg_adapt}/{len(cond_runs)}",
                "latency_ms": float(np.mean(lats)),
            })

    with open(args.output_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved raw_runs.json and summary.csv to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
