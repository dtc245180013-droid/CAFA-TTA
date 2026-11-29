import os
import numpy as np
from PIL import Image
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\CAFA-TTA")
DESKTOP_DIR = Path(r"C:\Users\Admin\OneDrive\Desktop\Anh_Mau_De_Test_Demo")
DESKTOP_DIR.mkdir(parents=True, exist_ok=True)

# Also create in local Desktop if exists
d2 = Path(r"C:\Users\Admin\Desktop\Anh_Mau_De_Test_Demo")
if d2.parent.exists():
    d2.mkdir(parents=True, exist_ok=True)

npz_path = ROOT / "data/raw/medmnist/pathmnist.npz"
data = np.load(npz_path)
images = data["test_images"]
labels = data["test_labels"].squeeze()

class_names = [
    ("ADI", "Mo_Mo_Adipose"),
    ("BACK", "Nen_Trang_Background"),
    ("DEB", "Manh_Vun_Debris"),
    ("LYM", "Te_Bao_Lympho"),
    ("MUC", "Chat_Nhay_Mucus"),
    ("MUS", "Co_Tron_Muscle"),
    ("NORM", "Niem_Mac_Binh_Thuong"),
    ("STR", "Mo_Dem_Stroma"),
    ("TUM", "Khoi_U_Ung_Thu"),
]

saved_paths = []
# Extract 2 clean samples for each class
for c_idx, (code, name_vn) in enumerate(class_names):
    matches = np.where(labels == c_idx)[0]
    for sample_no in range(min(2, len(matches))):
        img_idx = matches[sample_no]
        img_arr = images[img_idx]
        img = Image.fromarray(img_arr).resize((224, 224), Image.Resampling.NEAREST)
        
        filename = f"Lop_{c_idx+1:02d}_{code}_{name_vn}_Mau{sample_no+1}.png"
        out_p = DESKTOP_DIR / filename
        img.save(out_p)
        saved_paths.append(out_p)
        if d2.exists():
            img.save(d2 / filename)

# Also extract 2 color-shifted samples (to test adaptation!)
for c_idx in [7, 8]: # STR and TUM
    matches = np.where(labels == c_idx)[0]
    img_arr = images[matches[0]].astype(np.float32) / 255.0
    # Simulate color shift: clip(0.65*x + 0.18, 0, 1)^1.15
    shifted_arr = np.clip(0.65 * img_arr + 0.18, 0.0, 1.0) ** 1.15
    shifted_uint8 = (shifted_arr * 255.0).astype(np.uint8)
    img_shifted = Image.fromarray(shifted_uint8).resize((224, 224), Image.Resampling.NEAREST)
    
    code, name_vn = class_names[c_idx]
    filename = f"TestShift_{code}_{name_vn}_Bi_Lech_Mau.png"
    img_shifted.save(DESKTOP_DIR / filename)
    if d2.exists():
        img_shifted.save(d2 / filename)

print(f"Da trich xuat {len(saved_paths) + 2} anh mau vao: {DESKTOP_DIR}")
