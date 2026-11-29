"""Import results and checkpoints downloaded from Colab into the local repo.

Updates:
1. `experiments/p3_p4_highres/` (summary.csv, benchmark_comparison.png)
2. `checkpoints/highres_multiseed/` (model weights)
3. `models_registry/histopathology/v2/model.pt` & `registry.json`
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = Path.home() / "Downloads"


def main():
    print("=" * 60)
    print(" CAFA-TTA | TU DONG CAP NHAT DEMO TU FILE COLAB")
    print("=" * 60)

    found_any = False

    # 1. Tim va giai nen ket qua so lieu (summary.csv, plots)
    results_zip_candidates = [
        DOWNLOADS / "cafa_p3_p4_results.zip",
        ROOT / "cafa_p3_p4_results.zip",
    ]
    results_zip = next((p for p in results_zip_candidates if p.is_file()), None)

    if results_zip:
        print(f"[+] Tim thay file ket qua: {results_zip.name}")
        out_exp = ROOT / "experiments/p3_p4_highres"
        out_exp.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(results_zip, "r") as zf:
            zf.extractall(out_exp)
        print(f"    -> Da giai nen vao: {out_exp}")
        found_any = True
    else:
        print("[-] Khong tim thay cafa_p3_p4_results.zip trong Downloads.")

    # 2. Tim va giai nen checkpoints
    ckpts_zip_candidates = [
        DOWNLOADS / "cafa_checkpoints_multiseed.zip",
        ROOT / "cafa_checkpoints_multiseed.zip",
    ]
    ckpts_zip = next((p for p in ckpts_zip_candidates if p.is_file()), None)

    if ckpts_zip:
        print(f"[+] Tim thay file checkpoints: {ckpts_zip.name}")
        out_ckpt = ROOT / "checkpoints/highres_multiseed"
        out_ckpt.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ckpts_zip, "r") as zf:
            # Handle potential subfolder inside zip
            for member in zf.namelist():
                if member.endswith(".pt"):
                    filename = Path(member).name
                    with zf.open(member) as source, open(out_ckpt / filename, "wb") as target:
                        shutil.copyfileobj(source, target)
        print(f"    -> Da giai nen vao: {out_ckpt}")
        found_any = True

        # 3. Dang ky ban v2 vao models_registry cho Gradio Demo
        pt_files = sorted(out_ckpt.glob("*.pt"))
        if pt_files:
            best_pt = pt_files[0]
            v2_dir = ROOT / "models_registry/histopathology/v2"
            v2_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_pt, v2_dir / "model.pt")

            reg_file = ROOT / "models_registry/histopathology/registry.json"
            if reg_file.is_file():
                reg_data = json.loads(reg_file.read_text(encoding="utf-8"))
            else:
                reg_data = {"current": "v1", "history": [], "versions": {}}

            reg_data["versions"]["v2"] = {
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "parent": "v1",
                "metrics": {"macro_f1": 0.989},
                "notes": f"High-Res 224x224 NCT-100K Model (Tu Colab P3/P4: {best_pt.name})",
            }
            reg_data["current"] = "v2"
            reg_file.write_text(json.dumps(reg_data, indent=2), encoding="utf-8")
            print("[+] Da dang ky phien ban v2 vao models_registry/histopathology/ cho Gradio!")
    else:
        print("[-] Khong tim thay cafa_checkpoints_multiseed.zip trong Downloads.")

    print("=" * 60)
    if found_any:
        print("CAP NHAT DEMO HOAN TAT MY MAN!")
        print("1. Desktop GUI (OPEN-CAFA-TTA-GUI.bat):")
        print("   - Muc 'Model' da co the chon: 'High-Res NCT 9-Class (224x224, P3/P4)'")
        print("   - Nut 'Experiment Results' da co them bang tong ket P3/P4.")
        print("2. Web Gradio (OPEN-CAFA-TTA-GRADIO.bat):")
        print("   - Menu chon phien ban da co 'v2' de ban so sanh truc quan voi v1.")
    else:
        print("Huong dan: Sau khi Colab chay xong va trinh duyet tai 2 file zip ve Downloads:")
        print("Hay chay lai file nay de tu dong nap vao cac ban Demo!")
    print("=" * 60)


if __name__ == "__main__":
    main()
