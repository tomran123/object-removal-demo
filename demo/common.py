"""
Small shared helpers used across the demo: mask cleanup, image/mask I/O,
OpenVINO device resolution, model-I/O printing, timing and benchmark
formatting.
"""

import time
from typing import Dict, Optional

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
class Timer:
    """Context manager that measures wall-clock time in milliseconds."""

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        self.ms = 0.0
        return self

    def __exit__(self, *exc) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000.0


# --------------------------------------------------------------------------- #
# Mask helpers
# --------------------------------------------------------------------------- #
def cleanup_mask(mask_bool: np.ndarray, dilate_px: int = 15) -> np.ndarray:
    """Dilate the binary mask so LaMa also repaints the thin halo around the
    object (otherwise object edges tend to survive the inpainting).

    Args:
        mask_bool: HxW boolean/0-1 array.
        dilate_px: dilation radius in pixels (0 disables).
    Returns:
        HxW uint8 array with values {0, 1}.
    """
    m = (np.asarray(mask_bool) > 0).astype(np.uint8)
    if dilate_px and dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        m = cv2.dilate(m, k, iterations=1)
    return (m > 0).astype(np.uint8)


def mask_preview(image_rgb: np.ndarray, mask_bool: np.ndarray,
                 color=(255, 0, 0), alpha: float = 0.5) -> np.ndarray:
    """Overlay the mask on the image (red, semi-transparent) for a preview."""
    img = image_rgb.astype(np.float32).copy()
    m = (np.asarray(mask_bool) > 0)
    overlay = np.zeros_like(img)
    overlay[..., 0], overlay[..., 1], overlay[..., 2] = color
    img[m] = (1 - alpha) * img[m] + alpha * overlay[m]
    return img.clip(0, 255).astype(np.uint8)


def save_rgb(path, image_rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def save_mask(path, mask_bool: np.ndarray) -> None:
    cv2.imwrite(str(path), (np.asarray(mask_bool) > 0).astype(np.uint8) * 255)


# --------------------------------------------------------------------------- #
# OpenVINO helpers
# --------------------------------------------------------------------------- #
def resolve_device(requested: str = "AUTO") -> str:
    """Return a usable OpenVINO device string, falling back to CPU when the
    requested accelerator is not available."""
    import openvino as ov

    req = (requested or "AUTO").upper()
    if req == "AUTO":
        return "AUTO"

    core = ov.Core()
    available = core.available_devices  # e.g. ['CPU', 'GPU.0']
    if req == "CPU":
        return "CPU"
    if req.startswith("GPU"):
        if any(d.upper().startswith("GPU") for d in available):
            return requested
        print(f"[OV] Requested '{requested}' not in {available}; falling back to CPU.")
        return "CPU"
    if req in (d.upper() for d in available):
        return requested
    print(f"[OV] Requested '{requested}' not in {available}; falling back to CPU.")
    return "CPU"


def print_ov_io(compiled_model, name: str) -> None:
    """Print input/output names, shapes and element types of a compiled model
    (so nothing about the OV graph is hard-coded)."""
    print(f"[OV] {name}:")
    for port in compiled_model.inputs:
        try:
            pname = port.get_any_name()
        except Exception:  # noqa: BLE001
            pname = "<no-name>"
        print(f"      in  '{pname}'  shape={port.get_partial_shape()}  dtype={port.get_element_type()}")
    for port in compiled_model.outputs:
        try:
            pname = port.get_any_name()
        except Exception:  # noqa: BLE001
            pname = "<no-name>"
        print(f"      out '{pname}'  shape={port.get_partial_shape()}  dtype={port.get_element_type()}")


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
def format_benchmark(b: Dict) -> str:
    return (
        f"Backend: {b.get('backend', '?')}\n"
        f"Prompt: {b.get('prompt', '?')}\n"
        f"Detected objects: {b.get('detected', 0)}\n"
        f"SAM3 segmentation time: {b.get('sam3_ms', 0):.1f} ms\n"
        f"Mask cleanup time: {b.get('cleanup_ms', 0):.1f} ms\n"
        f"LaMa inpainting time: {b.get('lama_ms', 0):.1f} ms\n"
        f"Total time: {b.get('total_ms', 0):.1f} ms\n"
        f"Device: {b.get('device', '?')}"
    )


class ObjectNotFoundError(RuntimeError):
    """Raised when SAM3 finds no object for the given text prompt."""
