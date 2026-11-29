"""End-to-end Priority 3 & Priority 4 GPU Runner: High-Resolution (224x224) & Independent Multi-Seed Evaluation.

Workflow:
1. Prepares NCT-CRC-HE-100K (source) and Kather 2016 (external) at 224x224 with duplicate checks.
2. Trains N independent ResNet-18 source models (e.g., seeds 42, 123, 2026) via train_modality.py.
3. Calibrates the 3-signal Risk Gate strictly on each source model's validation split (zero target leakage).
4. Evaluates Source-only, BN-only, TENT, SAR, EATA, CAFA v3 (default), and CAFA v3 + Risk Gate on
   Kather 2016 (clean & shifted) across all independent source checkpoints.
5. Aggregates Mean +/- SD and 95% CI across independent training seeds (and patient-level accuracy if metadata present).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.cafa_soft_adapter import CAFASoftAdapter
from core.continual import build_model_from_checkpoint, eval_transform
from kernel.eata import EATAAdapter
from kernel.sar import SARAdapter
from kernel.tent import TentAdapter
from models.feature_extractor import ResNetFeatureExtractor

KATHER_TO_NCT = {
    "01_TUMOR": "TUM",
    "02_STROMA": "STR",
    "04_LYMPHO": "LYM",
    "05_DEBRIS": "DEB",
    "06_MUCOSA": "NORM",
    "07_ADIPOSE": "ADI",
    "08_EMPTY": "BACK",
}
HARMONISED = {"MUC": "DEB", "MUS": "STR"}


def extract_patient_id(filepath: str | Path) -> str:
    """Extract patient/slide identifier from Kather 2016 tile filenames (e.g., CRC-Prim-HE-01_...)."""
    name = Path(filepath).stem
    m = re.search(r"(?:HE|Prim-HE|patient)[-_]?(\d+)", name, re.IGNORECASE)
    if m:
        return f"patient_{m.group(1)}"
    parts = name.split("_")
    return parts[-1] if len(parts) > 1 else name


class HighResExternalDataset(Dataset):
    """Kather 2016 external dataset mapped to NCT-CRC-HE-100K label indices."""

    def __init__(self, kather_dir: Path, source_labels: list[str], size: int = 224, condition: str = "clean"):
        self.samples: list[tuple[Path, int, str]] = []
        self.source_labels = source_labels
        self.condition = condition
        self.size = size
        self.tfm = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        for cls_dir in sorted(kather_dir.iterdir()):
            if not cls_dir.is_dir() or cls_dir.name not in KATHER_TO_NCT:
                continue
            target_label = KATHER_TO_NCT[cls_dir.name]
            if target_label not in source_labels:
                continue
            y = source_labels.index(target_label)
            for p in sorted(cls_dir.rglob("*")):
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                    self.samples.append((p, y, extract_patient_id(p)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, y, pid = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.condition == "shifted":
            x01 = TF.to_tensor(TF.resize(rgb, [self.size, self.size]))
            x01 = (x01 * 0.65 + 0.18).clamp(0.0, 1.0).pow(1.15)
            # Apply ImageNet normalization matching eval_transform
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            x = (x01 - mean) / std
        else:
            x = self.tfm(rgb)
        return x, y, pid


def compute_batch_signals(
    base_model: torch.nn.Module,
    extractor: ResNetFeatureExtractor,
    norm_prototypes: torch.Tensor,
    x: torch.Tensor,
) -> tuple[float, float, float]:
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
        disagreement = (logits.argmax(dim=1) != (feats_norm @ norm_prototypes.T).argmax(dim=1)).float().mean()
        return float(dist.item()), float(ent.mean().item()), float(disagreement.item())


def calibrate_gate_on_source_val(
    base_model: torch.nn.Module,
    prototypes: torch.Tensor,
    val_dir: Path,
    size: int,
    device: torch.device,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[float, float, float]:
    val_tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    v_path = Path(val_dir)
    if (v_path / "val").is_dir():
        val_ds = ImageFolder(str(v_path / "val"), transform=val_tfm)
    elif v_path.name == "val" and v_path.is_dir():
        val_ds = ImageFolder(str(v_path), transform=val_tfm)
    else:
        # NCT dataset uses flat class folders: load_image_datasets handles deterministic 80/20 split
        from core.training_utils import load_image_datasets
        source_root = v_path.parent if v_path.name == "val" and not v_path.exists() else v_path
        _, val_ds, _ = load_image_datasets(source_root, val_tfm, val_tfm, seed=seed)

    rng = random.Random(42)
    indices = sorted(rng.sample(range(len(val_ds)), min(512, len(val_ds))))
    subset = torch.utils.data.Subset(val_ds, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)

    extractor = ResNetFeatureExtractor(base_model).to(device).eval()
    norm_protos = F.normalize(prototypes.detach().float().to(device), dim=1)

    dists, ents, disagrs = [], [], []
    for x, _ in loader:
        if len(x) < 2:
            continue
        x = x.to(device)
        d, e, dis = compute_batch_signals(base_model, extractor, norm_protos, x)
        dists.append(d)
        ents.append(e)
        disagrs.append(dis)

    return (
        float(np.percentile(dists, 95.0)),
        float(np.percentile(ents, 95.0)),
        float(np.percentile(disagrs, 95.0)),
    )


def evaluate_checkpoint(
    ckpt_path: Path,
    source_val_dir: Path,
    external_dir: Path,
    condition: str,
    seed: int,
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    labels = list(ckpt["labels"])
    size = int(ckpt["input_size"])
    prototypes = ckpt["prototypes"].to(device)

    base_model = build_model_from_checkpoint(ckpt).to(device).eval()
    tau_shift, tau_ent, tau_dis = calibrate_gate_on_source_val(
        base_model, prototypes, source_val_dir, size=size, device=device, batch_size=batch_size, seed=seed
    )

    ext_ds = HighResExternalDataset(external_dir, labels, size=size, condition=condition)
    loader = DataLoader(ext_ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))

    src_model = copy.deepcopy(base_model).eval()
    bn_only = copy.deepcopy(base_model)
    bn_only.requires_grad_(False)
    bn_only.train()

    tent = TentAdapter(copy.deepcopy(base_model), learning_rate=1e-4)
    sar = SARAdapter(ResNetFeatureExtractor(copy.deepcopy(base_model)), lr=1e-4)
    eata = EATAAdapter(ResNetFeatureExtractor(copy.deepcopy(base_model)), lr=1e-4)
    cafa_def = CAFASoftAdapter(ResNetFeatureExtractor(copy.deepcopy(base_model)), prototypes, lr=1e-4, lambda_align=0.05)
    cafa_rg = CAFASoftAdapter(
        ResNetFeatureExtractor(copy.deepcopy(base_model)),
        prototypes,
        lr=1e-3,
        lambda_align=0.25,
        entropy_floor=0.1,
        max_entropy=0.75,
        alignment_loss_type="distribution",
    )

    methods = ["source_only", "bn_only", "tent", "sar", "eata", "cafa_v3_default", "cafa_v3_risk_gate"]
    preds_map = {m: [] for m in methods}
    trues, pids = [], []

    src_ext = ResNetFeatureExtractor(src_model).eval()
    norm_protos = F.normalize(prototypes.detach().float(), dim=1)

    for x, y, pid_batch in loader:
        if len(y) < 2:
            continue
        x = x.to(device)
        trues.extend(y.tolist())
        pids.extend(list(pid_batch))

        with torch.inference_mode():
            preds_map["source_only"].extend(src_model(x).argmax(1).cpu().tolist())
            preds_map["bn_only"].extend(bn_only(x).argmax(1).cpu().tolist())

        for name, adapter in (("tent", tent), ("sar", sar), ("eata", eata), ("cafa_v3_default", cafa_def)):
            adapter.adapt(x)
            with torch.no_grad():
                preds_map[name].extend(adapter.predict(x).argmax(1).cpu().tolist())

        d, e, dis = compute_batch_signals(base_model, src_ext, norm_protos, x)
        if (d > tau_shift) or (e > tau_ent) or (dis > tau_dis):
            cafa_rg.adapt(x)
            with torch.no_grad():
                preds_map["cafa_v3_risk_gate"].extend(cafa_rg.predict(x).argmax(1).cpu().tolist())
        else:
            with torch.inference_mode():
                preds_map["cafa_v3_risk_gate"].extend(src_model(x).argmax(1).cpu().tolist())

    trues_np = np.array(trues)
    res = {}
    for m in methods:
        p_np = np.array(preds_map[m])
        strict_acc = float(accuracy_score(trues_np, p_np) * 100.0)
        harm_p = np.array([labels.index(HARMONISED.get(labels[idx], labels[idx])) for idx in p_np])
        harm_t = np.array([labels.index(HARMONISED.get(labels[idx], labels[idx])) for idx in trues_np])
        harm_acc = float(accuracy_score(harm_t, harm_p) * 100.0)
        macro_f1 = float(f1_score(trues_np, p_np, average="macro", zero_division=0) * 100.0)

        # Patient-level mean accuracy across unique patient IDs
        pat_correct = defaultdict(list)
        for p_id, ok in zip(pids, (p_np == trues_np).tolist()):
            pat_correct[p_id].append(float(ok))
        pat_acc = float(np.mean([np.mean(v) for v in pat_correct.values()]) * 100.0)

        res[m] = {
            "strict_acc": strict_acc,
            "harmonised_acc": harm_acc,
            "macro_f1": macro_f1,
            "patient_mean_acc": pat_acc,
            "n_patients": len(pat_correct),
        }
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ROOT / "data/prepared")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--output-dir", type=Path, default=ROOT / "experiments/p3_p4_highres")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running P3/P4 High-Res Multi-Seed Pipeline on device={device}", flush=True)

    if not args.skip_download:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/prepare_medical_datasets.py"),
                "--root",
                str(args.data_root),
                "--datasets",
                "kather2016",
                "nct_crc_100k",
                "--check-duplicates",
            ],
            check=True,
        )

    nct_dir = args.data_root / "histopathology/nct_crc_100k"
    kather_dir = args.data_root / "histopathology/kather2016"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / "checkpoints/highres_multiseed"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_runs = []
    for seed in args.seeds:
        ckpt_path = ckpt_dir / f"nct_resnet18_s{seed}.pt"
        if ckpt_path.is_file():
            print(f"[RESUME] Checkpoint {ckpt_path.name} already exists; reusing without retraining.", flush=True)
        elif not args.skip_train:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/train_modality.py"),
                    "--modality",
                    "histopathology",
                    "--data-dir",
                    str(nct_dir),
                    "--size",
                    "224",
                    "--augment",
                    "strong",
                    "--epochs",
                    str(args.epochs),
                    "--seed",
                    str(seed),
                    "--output-checkpoint",
                    str(ckpt_path),
                ],
                check=True,
            )

        for cond in ("clean", "shifted"):
            metrics = evaluate_checkpoint(
                ckpt_path, nct_dir, kather_dir, condition=cond, seed=seed, device=device, batch_size=args.batch_size
            )
            all_runs.append({"seed": seed, "condition": cond, "metrics": metrics})
            print(
                f"[Seed={seed} | {cond}] Source={metrics['source_only']['harmonised_acc']:.2f}% | "
                f"TENT={metrics['tent']['harmonised_acc']:.2f}% | "
                f"CAFA+RG={metrics['cafa_v3_risk_gate']['harmonised_acc']:.2f}%",
                flush=True,
            )

    with open(args.output_dir / "raw_runs.json", "w", encoding="utf-8") as f:
        json.dump(all_runs, f, indent=2)

    methods = list(all_runs[0]["metrics"].keys())
    rows = []
    for cond in ("clean", "shifted"):
        c_runs = [r for r in all_runs if r["condition"] == cond]
        for m in methods:
            s_acc = [r["metrics"][m]["strict_acc"] for r in c_runs]
            h_acc = [r["metrics"][m]["harmonised_acc"] for r in c_runs]
            p_acc = [r["metrics"][m]["patient_mean_acc"] for r in c_runs]
            f1s = [r["metrics"][m]["macro_f1"] for r in c_runs]
            n_seeds = len(c_runs)
            h_std = float(np.std(h_acc, ddof=1)) if n_seeds > 1 else 0.0
            ci95 = 1.96 * h_std / np.sqrt(max(n_seeds, 1))
            rows.append({
                "condition": cond,
                "method": m,
                "strict_acc_mean": float(np.mean(s_acc)),
                "harmonised_acc_mean": float(np.mean(h_acc)),
                "harmonised_acc_std": h_std,
                "harmonised_ci95": float(ci95),
                "patient_acc_mean": float(np.mean(p_acc)),
                "macro_f1_mean": float(np.mean(f1s)),
            })

    with open(args.output_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved P3/P4 results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
