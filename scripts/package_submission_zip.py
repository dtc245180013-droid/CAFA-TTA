import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\CAFA-TTA")
DESKTOP_REPORT = Path(r"C:\Users\Admin\OneDrive\Desktop\CAFA-TTA_Ket_Qua_Bao_Cao")
DESKTOP_ZIP = Path(r"C:\Users\Admin\OneDrive\Desktop\CAFA-TTA_NOP_BAI_HOAN_CHINH.zip")

# 1. Update Desktop report folder
p3p4_src = ROOT / "experiments/p3_p4_highres"
if p3p4_src.exists():
    target_p3_p4 = DESKTOP_REPORT / "P3_P4_HighRes_KetQua"
    if target_p3_p4.exists():
        shutil.rmtree(target_p3_p4)
    shutil.copytree(p3p4_src, target_p3_p4)
    print(f"Copied P3_P4 results to: {target_p3_p4}")

# Also copy to C:\Users\Admin\Desktop\CAFA-TTA_Ket_Qua_Bao_Cao if it exists
d2 = Path(r"C:\Users\Admin\Desktop\CAFA-TTA_Ket_Qua_Bao_Cao")
if d2.exists() and p3p4_src.exists():
    t2 = d2 / "P3_P4_HighRes_KetQua"
    if t2.exists():
        shutil.rmtree(t2)
    shutil.copytree(p3p4_src, t2)

# 2. Create the clean submission ZIP
exclude_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "wandb"}
exclude_exts = {".pyc", ".tmp"}

print(f"Creating submission zip: {DESKTOP_ZIP} ...")
with zipfile.ZipFile(DESKTOP_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(ROOT):
        # Exclude directories in-place
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for f in files:
            if any(f.endswith(ext) for ext in exclude_exts):
                continue
            abs_path = Path(root) / f
            rel_path = abs_path.relative_to(ROOT)
            zf.write(abs_path, arcname=f"CAFA-TTA/{rel_path}")

print(f"ZIP created successfully! Size: {DESKTOP_ZIP.stat().st_size / (1024*1024):.2f} MB")
