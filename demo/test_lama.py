"""
Step 1 - Run LaMa on its own (image + mask -> inpainted image).

This verifies the native PyTorch LaMa path (and optionally the OpenVINO path)
independently of SAM3. If no mask is given, a rectangular test mask is drawn in
the middle of the image so you can eyeball the result.

Examples:
    python -m demo.test_lama
    python -m demo.test_lama --image path/to/img.jpg --mask path/to/mask.png
    python -m demo.test_lama --openvino --device CPU
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from demo import config
from demo.common import Timer, save_mask, save_rgb


def _load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _default_mask(h: int, w: int) -> np.ndarray:
    """A centered rectangle covering ~the middle third of the image."""
    mask = np.zeros((h, w), dtype=np.uint8)
    y0, y1 = h // 3, 2 * h // 3
    x0, x1 = w // 3, 2 * w // 3
    mask[y0:y1, x0:x1] = 1
    return mask


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone LaMa inpainting test.")
    parser.add_argument("--image", type=str, default=str(config.TEST_IMAGES_DIR / "kitchen.jpg"))
    parser.add_argument("--mask", type=str, default=None,
                        help="Optional mask PNG (white=remove). Defaults to a center rectangle.")
    parser.add_argument("--openvino", action="store_true", help="Use the OpenVINO backend.")
    parser.add_argument("--device", type=str, default="AUTO", help="OpenVINO device (CPU/GPU/AUTO).")
    args = parser.parse_args()

    config.ensure_output_dir()
    config.check_paths()  # SAM3 paths are not needed here, but big-lama is checked below.

    image = _load_image(Path(args.image))
    h, w = image.shape[:2]
    print(f"[test_lama] image: {args.image} ({w}x{h})")

    if args.mask:
        m = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(f"Could not read mask: {args.mask}")
        if m.shape[:2] != (h, w):
            print(f"[test_lama] resizing mask {m.shape[:2]} -> {(h, w)}")
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = (m > 127).astype(np.uint8)
    else:
        mask = _default_mask(h, w)
        print("[test_lama] using default center-rectangle mask")

    if args.openvino:
        from demo.lama_inpainter import LamaInpainterOV
        print(f"[test_lama] backend = OpenVINO (device={args.device})")
        inpainter = LamaInpainterOV(device=args.device)
    else:
        from demo.lama_inpainter import LamaInpainter
        print("[test_lama] backend = PyTorch (CPU)")
        inpainter = LamaInpainter(device="cpu")

    # First call may include lazy OV compile; run once then time a clean pass.
    _ = inpainter.inpaint(image, mask)
    with Timer() as t:
        result = inpainter.inpaint(image, mask)
    print(f"[test_lama] inpaint time: {t.ms:.1f} ms")

    in_path = config.OUTPUT_DIR / "test_lama_input.png"
    mask_path = config.OUTPUT_DIR / "test_lama_mask.png"
    res_path = config.OUTPUT_DIR / "test_lama_result.png"
    save_rgb(in_path, image)
    save_mask(mask_path, mask)
    save_rgb(res_path, result)
    print(f"[test_lama] saved:\n  {in_path}\n  {mask_path}\n  {res_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
