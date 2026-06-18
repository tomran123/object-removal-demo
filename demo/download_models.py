"""
Download the pretrained big-lama checkpoint used by the LaMa inpainter.

The cloned LaMa repo ships code only (no weights), so we fetch the widely used
``big-lama`` model (config.yaml + models/best.ckpt) from a public mirror.

Usage:
    python -m demo.download_models
"""

import sys
import zipfile
from pathlib import Path

import requests

from demo import config

# Public mirror of the official big-lama model (config.yaml + models/best.ckpt).
BIG_LAMA_URL = "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip"


def _download(url: str, dst: Path, chunk: int = 1 << 20) -> None:
    print(f"[download] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            for part in r.iter_content(chunk_size=chunk):
                if not part:
                    continue
                f.write(part)
                done += len(part)
                if total:
                    pct = done * 100 / total
                    print(f"\r[download] {done/1e6:7.1f} / {total/1e6:7.1f} MB ({pct:5.1f}%)",
                          end="", flush=True)
        print()


def download_big_lama(force: bool = False) -> Path:
    """Ensure big-lama is present locally. Returns the checkpoint directory."""
    ckpt = config.LAMA_CHECKPOINT_DIR / "models" / "best.ckpt"
    cfg = config.LAMA_CHECKPOINT_DIR / "config.yaml"
    if ckpt.exists() and cfg.exists() and not force:
        print(f"[download] big-lama already present at {config.LAMA_CHECKPOINT_DIR}")
        return config.LAMA_CHECKPOINT_DIR

    models_dir = config.LAMA_CHECKPOINT_DIR.parent
    models_dir.mkdir(parents=True, exist_ok=True)
    zip_path = models_dir / "big-lama.zip"

    try:
        _download(BIG_LAMA_URL, zip_path)
    except Exception as ex:  # noqa: BLE001 - want a friendly message for any failure
        raise RuntimeError(
            "Failed to download big-lama automatically.\n"
            f"  Reason: {ex}\n\n"
            "Manual fix: download big-lama.zip from\n"
            f"  {BIG_LAMA_URL}\n"
            "or the official Google Drive linked in lama/README.md, then extract it so that:\n"
            f"  {config.LAMA_CHECKPOINT_DIR / 'config.yaml'}\n"
            f"  {config.LAMA_CHECKPOINT_DIR / 'models' / 'best.ckpt'}\n"
            "exist."
        ) from ex

    print("[download] extracting ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(models_dir)
    zip_path.unlink(missing_ok=True)

    if not (ckpt.exists() and cfg.exists()):
        raise RuntimeError(
            f"Extraction finished but expected files are missing under {config.LAMA_CHECKPOINT_DIR}. "
            "Please check the archive layout."
        )
    print(f"[download] big-lama ready at {config.LAMA_CHECKPOINT_DIR}")
    return config.LAMA_CHECKPOINT_DIR


if __name__ == "__main__":
    try:
        download_big_lama(force="--force" in sys.argv)
    except Exception as ex:  # noqa: BLE001
        print(f"ERROR: {ex}", file=sys.stderr)
        sys.exit(1)
