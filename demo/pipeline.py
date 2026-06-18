"""
End-to-end object-removal pipeline: SAM3 (text -> mask) + LaMa (inpaint).

A single ``backend`` flag selects PyTorch (native) or OpenVINO for *both*
stages, matching the demo's "Use OpenVINO: True/False" switch.

Pipeline stages (each timed for the benchmark):
    1. SAM3 text-prompted segmentation  -> merged binary mask
    2. Mask cleanup (dilation)          -> repaint the halo around the object
    3. LaMa inpainting                  -> fill the masked region
"""

from typing import Dict, Optional, Tuple

import numpy as np

from demo import config
from demo.common import (
    ObjectNotFoundError,
    Timer,
    cleanup_mask,
    mask_preview,
    save_mask,
    save_rgb,
)
from demo.lama_inpainter import LamaInpainter, LamaInpainterOV
from demo.sam3_segmenter import Sam3Segmenter


def _to_rgb_array(image) -> np.ndarray:
    """Accept a PIL image or numpy array and return an HxWx3 uint8 RGB array."""
    from PIL import Image

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr).astype(np.uint8)


class ObjectRemovalPipeline:
    """SAM3 + LaMa object removal. ``backend`` is 'pytorch' or 'openvino'."""

    def __init__(self, backend: str = "pytorch", device: str = "AUTO",
                 confidence: float = config.SAM3_CONFIDENCE):
        self.backend = backend.lower()
        self.requested_device = device
        config.check_paths(require_lama_ckpt=True)

        self.segmenter = Sam3Segmenter(backend=self.backend, device=device,
                                       confidence=confidence)

        if self.backend == "openvino":
            self.backend_label = "OpenVINO"
            self.inpainter = LamaInpainterOV(
                device=device, checkpoint_dir=config.LAMA_CHECKPOINT_DIR
            )
        elif self.backend == "pytorch":
            self.backend_label = "PyTorch"
            self.inpainter = LamaInpainter(
                checkpoint_dir=config.LAMA_CHECKPOINT_DIR, device="cpu"
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        # Device label reported in the benchmark (SAM3 resolves the real one).
        self.device_label = getattr(self.segmenter, "device_label", "CPU")

    def run(self, image, prompt: str, dilate_px: int = 15,
            save: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Remove the object matching ``prompt`` from ``image``.

        Returns ``(result_rgb, mask_preview_rgb, benchmark)``.
        Raises ObjectNotFoundError when SAM3 detects nothing.
        """
        image_rgb = _to_rgb_array(image)
        config.ensure_output_dir()

        # 1. SAM3 segmentation
        print(f"[pipeline] SAM3 segmenting prompt='{prompt}' ...")
        seg = self.segmenter.segment(image_rgb, prompt)
        sam3_ms = seg["time_ms"]
        if seg["mask"] is None or seg["count"] == 0:
            raise ObjectNotFoundError(
                f"SAM3 found no object for prompt '{prompt}'. "
                "Try a different / simpler word, or lower the confidence threshold."
            )
        print(f"[pipeline] detected {seg['count']} object(s); "
              f"scores={[round(s, 3) for s in seg['scores']]}")

        # mask is HxW bool at the original image resolution
        if seg["mask"].shape != image_rgb.shape[:2]:
            raise ValueError(
                f"Mask shape {seg['mask'].shape} does not match image "
                f"{image_rgb.shape[:2]}."
            )

        # 2. Mask cleanup (dilation)
        with Timer() as t:
            mask = cleanup_mask(seg["mask"], dilate_px=dilate_px)
        cleanup_ms = t.ms

        # 3. LaMa inpainting
        print(f"[pipeline] LaMa inpainting ({self.backend_label}) ...")
        with Timer() as t:
            result = self.inpainter.inpaint(image_rgb, mask)
        lama_ms = t.ms

        total_ms = sam3_ms + cleanup_ms + lama_ms
        benchmark = {
            "backend": self.backend_label,
            "prompt": prompt,
            "detected": seg["count"],
            "sam3_ms": sam3_ms,
            "cleanup_ms": cleanup_ms,
            "lama_ms": lama_ms,
            "total_ms": total_ms,
            "device": self.device_label,
        }

        preview = mask_preview(image_rgb, mask)
        if save:
            save_mask(config.LATEST_MASK, mask)
            save_rgb(config.LATEST_RESULT, result)
            print(f"[pipeline] saved {config.LATEST_MASK.name} and "
                  f"{config.LATEST_RESULT.name} to {config.OUTPUT_DIR}")

        return result, preview, benchmark
