"""
Command-line runner for the full SAM3 + LaMa object-removal pipeline
(Step 2 = PyTorch backend, Step 3 = OpenVINO backend).

Examples
--------
PyTorch:
    python -m demo.run_demo --image sam3/test_images/cat_remote.jpg --prompt cat

OpenVINO (CPU):
    python -m demo.run_demo --image sam3/test_images/cat_remote.jpg --prompt cat \
        --openvino --device CPU
"""

import argparse
import sys

from PIL import Image

from demo import config
from demo.common import ObjectNotFoundError, format_benchmark, save_rgb
from demo.pipeline import ObjectRemovalPipeline


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SAM3 + LaMa object removal")
    p.add_argument("--image", required=True, help="path to the input image")
    p.add_argument("--prompt", required=True, help="text prompt of the object to remove")
    p.add_argument("--openvino", action="store_true", help="use the OpenVINO backend")
    p.add_argument("--device", default="AUTO", help="OpenVINO device: CPU / GPU / AUTO")
    p.add_argument("--dilate", type=int, default=15, help="mask dilation radius in px")
    p.add_argument("--confidence", type=float, default=config.SAM3_CONFIDENCE,
                   help="SAM3 detection confidence threshold")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    backend = "openvino" if args.openvino else "pytorch"

    image = Image.open(args.image).convert("RGB")

    pipeline = ObjectRemovalPipeline(
        backend=backend, device=args.device, confidence=args.confidence
    )

    try:
        result, _preview, benchmark = pipeline.run(
            image, args.prompt, dilate_px=args.dilate
        )
    except ObjectNotFoundError as e:
        print(f"\n[ERROR] {e}")
        return 2

    print("\n" + "=" * 40)
    print(format_benchmark(benchmark))
    print("=" * 40)
    print(f"\nResult saved to: {config.LATEST_RESULT}")
    print(f"Mask saved to:   {config.LATEST_MASK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
