"""
Central configuration for the SAM3 + LaMa object-removal demo.

Holds every absolute path the demo needs and wires up ``sys.path`` so the
local SAM3 package and the local LaMa package can be imported regardless of
the current working directory.

Nothing here downloads or loads a model; it only describes *where* things live.
"""

import os
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# demo/ lives directly under the workspace root (object_removal/).
DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent

# ---- SAM3 (already working locally) --------------------------------------- #
SAM3_DIR = ROOT / "sam3"                 # contains ov_sam3_helper.py, ov_models/, ...
SAM3_PKG_ROOT = SAM3_DIR / "sam3"        # repo root that contains the `sam3` python package
OV_MODELS_DIR = SAM3_DIR / "ov_models"   # converted OpenVINO IR for SAM3
SAM3_CHECKPOINT = SAM3_DIR / "sam3_model" / "sam3.pt"
BPE_PATH = SAM3_PKG_ROOT / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
TEST_IMAGES_DIR = SAM3_DIR / "test_images"

# ---- LaMa ----------------------------------------------------------------- #
LAMA_DIR = ROOT / "lama"                 # the cloned LaMa code (saicinpainting/, ...)
# big-lama pretrained checkpoint directory (config.yaml + models/best.ckpt).
# Downloaded on demand by demo.download_models.
LAMA_CHECKPOINT_DIR = DEMO_DIR / "models" / "big-lama"
# Where the converted LaMa OpenVINO IR is cached.
LAMA_OV_DIR = DEMO_DIR / "models" / "lama_ov"
LAMA_OV_XML = LAMA_OV_DIR / "lama.xml"

# ---- Outputs -------------------------------------------------------------- #
OUTPUT_DIR = DEMO_DIR / "outputs"
LATEST_MASK = OUTPUT_DIR / "latest_mask.png"
LATEST_RESULT = OUTPUT_DIR / "latest_result.png"

# Pad images/masks so each side is a multiple of this (LaMa requirement).
PAD_MODULO = 8

# Default SAM3 detection confidence threshold.
SAM3_CONFIDENCE = 0.5


def setup_sys_path() -> None:
    """Make the local SAM3 and LaMa packages importable."""
    for p in (str(SAM3_DIR), str(SAM3_PKG_ROOT), str(LAMA_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def check_paths(require_lama_ckpt: bool = False) -> None:
    """Validate that the prerequisite SAM3 files exist; raise a clear error if not."""
    missing = []
    if not SAM3_CHECKPOINT.exists():
        missing.append(f"SAM3 checkpoint: {SAM3_CHECKPOINT}")
    if not BPE_PATH.exists():
        missing.append(f"SAM3 BPE vocab: {BPE_PATH}")
    if not OV_MODELS_DIR.exists():
        missing.append(f"SAM3 OpenVINO IR dir: {OV_MODELS_DIR}")
    if require_lama_ckpt and not (LAMA_CHECKPOINT_DIR / "models" / "best.ckpt").exists():
        missing.append(
            f"LaMa checkpoint: {LAMA_CHECKPOINT_DIR} "
            "(run `python -m demo.download_models` first)"
        )
    if missing:
        raise FileNotFoundError(
            "Missing required files:\n  - " + "\n  - ".join(missing)
        )


# Run path wiring at import time so `import demo.config` is enough.
setup_sys_path()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
