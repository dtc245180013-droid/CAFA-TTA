"""Unit tests for Priority 3 & 4 high-resolution multi-seed pipeline and Colab notebook."""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_p3_p4_highres_multiseed import HighResExternalDataset, extract_patient_id


def test_extract_patient_id():
    assert extract_patient_id("10001_CRC-Prim-HE-07_022.tif_Row_1_Col_1.png") == "patient_07"
    assert extract_patient_id("sample_patient_03.png") == "patient_03"


def test_highres_external_dataset_mapping(tmp_path):
    (tmp_path / "01_TUMOR").mkdir()
    (tmp_path / "03_COMPLEX").mkdir()  # Unmapped class should be skipped
    Image.new("RGB", (64, 64), (100, 50, 120)).save(tmp_path / "01_TUMOR" / "CRC-Prim-HE-02_tile1.png")
    Image.new("RGB", (64, 64), (100, 50, 120)).save(tmp_path / "03_COMPLEX" / "tile2.png")

    source_labels = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
    ds = HighResExternalDataset(tmp_path, source_labels, size=224, condition="shifted")
    assert len(ds) == 1
    x, y, pid = ds[0]
    assert x.shape == (3, 224, 224)
    assert y == source_labels.index("TUM")
    assert pid == "patient_02"


def test_colab_notebook_is_valid_json():
    nb_path = ROOT / "notebooks/CAFA_TTA_P3_P4_Colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4
