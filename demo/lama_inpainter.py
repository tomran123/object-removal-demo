"""
LaMa inpainting backend (PyTorch native + OpenVINO).

We deliberately avoid LaMa's training/dataset import chain (it pins very old
albumentations/imgaug/pytorch-lightning that don't work on modern Python).
Instead we build the ``FFCResNetGenerator`` directly from big-lama's
``config.yaml`` and load only the generator weights from the checkpoint.

Public API (identical for both backends):
    inpainter = LamaInpainter(device="cpu")            # or LamaInpainterOV(device="AUTO")
    result_rgb_uint8 = inpainter.inpaint(image_rgb_uint8, mask_bool)
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from demo import config
from demo.common import print_ov_io, resolve_device


# --------------------------------------------------------------------------- #
# Tiny preprocessing helpers (vendored from saicinpainting.evaluation.data to
# avoid importing that package, which pulls in easydict/lpips/etc.)
# --------------------------------------------------------------------------- #
def ceil_modulo(x: int, mod: int) -> int:
    if x % mod == 0:
        return x
    return (x // mod + 1) * mod


def pad_img_to_modulo(img_chw: np.ndarray, mod: int) -> np.ndarray:
    """Symmetric-pad a CxHxW array so H and W are multiples of ``mod``."""
    channels, height, width = img_chw.shape
    out_h = ceil_modulo(height, mod)
    out_w = ceil_modulo(width, mod)
    return np.pad(img_chw, ((0, 0), (0, out_h - height), (0, out_w - width)), mode="symmetric")


def preprocess(image_rgb: np.ndarray, mask: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Convert an RGB image + binary mask to padded CHW float32 arrays.

    Args:
        image_rgb: HxWx3 uint8 RGB image.
        mask: HxW (or HxWx1) mask, any dtype; non-zero == "remove".
    Returns:
        (image_chw_padded[3,H',W'], mask_chw_padded[1,H',W'], (orig_h, orig_w))
    """
    image_rgb = np.asarray(image_rgb)
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if image_rgb.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Image and mask shape mismatch: image={image_rgb.shape[:2]} mask={mask.shape[:2]}"
        )

    img = image_rgb.astype(np.float32) / 255.0          # HWC [0,1]
    img = np.transpose(img, (2, 0, 1))                  # CHW
    msk = (mask > 0).astype(np.float32)[None, ...]      # 1HW {0,1}

    orig_h, orig_w = img.shape[1], img.shape[2]
    img = pad_img_to_modulo(img, config.PAD_MODULO)
    msk = pad_img_to_modulo(msk, config.PAD_MODULO)
    return img, msk, (orig_h, orig_w)


def postprocess(out_chw: np.ndarray, orig_hw: Tuple[int, int]) -> np.ndarray:
    """CHW float [0,1] -> HxWx3 uint8 RGB, cropped to the original size."""
    out = np.transpose(out_chw, (1, 2, 0))             # HWC
    out = np.clip(out, 0.0, 1.0)
    h, w = orig_hw
    out = out[:h, :w]
    return (out * 255.0).round().astype(np.uint8)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class LamaWrapper(torch.nn.Module):
    """(image, mask) -> inpainted image.

    Reproduces ``DefaultInpaintingTrainingModule.forward`` for the predict path:
        masked = image * (1 - mask)
        pred   = generator(cat([masked, mask]))
        out    = mask * pred + (1 - mask) * image
    """

    def __init__(self, generator: torch.nn.Module):
        super().__init__()
        self.generator = generator

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = image * (1.0 - mask)
        x = torch.cat([masked, mask], dim=1)            # (B,4,H,W)
        pred = self.generator(x)
        return mask * pred + (1.0 - mask) * image


def load_lama_generator(checkpoint_dir: Optional[Path] = None,
                        device: str = "cpu") -> torch.nn.Module:
    """Build FFCResNetGenerator from config.yaml and load generator weights."""
    from omegaconf import OmegaConf
    from saicinpainting.training.modules.ffc import FFCResNetGenerator

    checkpoint_dir = Path(checkpoint_dir or config.LAMA_CHECKPOINT_DIR)
    cfg_path = checkpoint_dir / "config.yaml"
    ckpt_path = checkpoint_dir / "models" / "best.ckpt"
    if not cfg_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(
            f"big-lama checkpoint not found under {checkpoint_dir}. "
            "Run `python -m demo.download_models` first."
        )

    cfg = OmegaConf.load(cfg_path)
    gen_kwargs = OmegaConf.to_container(cfg.generator, resolve=True)
    gen_kwargs.pop("kind", None)
    print(f"[LaMa] building FFCResNetGenerator (input_nc={gen_kwargs.get('input_nc')}, "
          f"add_out_act={gen_kwargs.get('add_out_act')})")
    generator = FFCResNetGenerator(**gen_kwargs)

    # Trusted local checkpoint -> weights_only=False (it embeds a Lightning object,
    # which torch>=2.6 refuses to unpickle under the default weights_only=True).
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    full_sd = state["state_dict"] if "state_dict" in state else state
    gen_sd = {k[len("generator."):]: v for k, v in full_sd.items() if k.startswith("generator.")}
    missing, unexpected = generator.load_state_dict(gen_sd, strict=False)
    if missing:
        print(f"[LaMa] WARNING: {len(missing)} missing generator keys (first few: {missing[:3]})")
    if unexpected:
        print(f"[LaMa] WARNING: {len(unexpected)} unexpected keys (first few: {unexpected[:3]})")

    generator = generator.to(device).eval()
    for p in generator.parameters():
        p.requires_grad_(False)
    print(f"[LaMa] generator loaded on {device} "
          f"({sum(p.numel() for p in generator.parameters()) / 1e6:.1f}M params)")
    return generator


class LamaInpainter:
    """PyTorch (native) LaMa inpainter."""

    def __init__(self, checkpoint_dir: Optional[Path] = None, device: str = "cpu"):
        self.device = device
        self.generator = load_lama_generator(checkpoint_dir, device=device)
        self.model = LamaWrapper(self.generator).to(device).eval()

    @torch.inference_mode()
    def inpaint(self, image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        img, msk, orig_hw = preprocess(image_rgb, mask)
        image_t = torch.from_numpy(img).unsqueeze(0).to(self.device)   # (1,3,H,W)
        mask_t = torch.from_numpy(msk).unsqueeze(0).to(self.device)    # (1,1,H,W)
        out = self.model(image_t, mask_t)[0].cpu().numpy()             # (3,H,W)
        return postprocess(out, orig_hw)


# --------------------------------------------------------------------------- #
# OpenVINO
# --------------------------------------------------------------------------- #
def convert_lama_to_ov(checkpoint_dir: Optional[Path] = None,
                       out_xml: Optional[Path] = None,
                       example_size: Tuple[int, int] = (512, 512),
                       force: bool = False) -> Path:
    """Convert the LaMa generator (wrapped) to OpenVINO IR with dynamic H/W.

    The IR takes two inputs (image[1,3,H,W], mask[1,1,H,W]) and returns the
    final inpainted image, so the OV pipeline I/O matches the PyTorch one.
    """
    import openvino as ov

    out_xml = Path(out_xml or config.LAMA_OV_XML)
    if out_xml.exists() and not force:
        print(f"[LaMa-OV] reusing existing IR at {out_xml}")
        return out_xml

    generator = load_lama_generator(checkpoint_dir, device="cpu")
    wrapper = LamaWrapper(generator).eval()

    h, w = example_size
    example = (torch.zeros(1, 3, h, w, dtype=torch.float32),
               torch.zeros(1, 1, h, w, dtype=torch.float32))

    print(f"[LaMa-OV] converting to OpenVINO IR (dynamic H/W, trace size {h}x{w}) ...")
    ov_model = ov.convert_model(
        wrapper,
        example_input=example,
        input=[ov.PartialShape([1, 3, -1, -1]), ov.PartialShape([1, 1, -1, -1])],
    )
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(out_xml))
    print(f"[LaMa-OV] saved IR to {out_xml}")
    return out_xml


class LamaInpainterOV:
    """OpenVINO LaMa inpainter. Converts the IR on first use if needed."""

    def __init__(self, xml_path: Optional[Path] = None, device: str = "AUTO",
                 checkpoint_dir: Optional[Path] = None):
        import openvino as ov

        self.xml_path = Path(xml_path or config.LAMA_OV_XML)
        if not self.xml_path.exists():
            convert_lama_to_ov(checkpoint_dir, self.xml_path)

        self.core = ov.Core()
        self.device = resolve_device(device)
        self._base_model = self.core.read_model(self.xml_path)
        self._compiled_cache = {}
        # Try a dynamic compile up front; if the device rejects dynamic FFT we
        # will fall back to per-size static compilation in inpaint().
        self._dynamic = None
        try:
            self._dynamic = self._compile(self._base_model)
            print_ov_io(self._dynamic, f"LaMa (dynamic) @ {self.device}")
        except Exception as ex:  # noqa: BLE001
            print(f"[LaMa-OV] dynamic compile failed ({ex}); will compile per input size.")

    def _compile(self, model):
        import openvino as ov

        try:
            return self.core.compile_model(model, self.device)
        except Exception as ex:  # noqa: BLE001
            if self.device != "CPU":
                print(f"[LaMa-OV] compile on '{self.device}' failed ({ex}); falling back to CPU.")
                self.device = "CPU"
                return self.core.compile_model(model, "CPU")
            raise

    def _compiled_for(self, h: int, w: int):
        """Return a compiled model whose spatial dims are fixed to (h, w)."""
        import openvino as ov

        key = (h, w)
        if key in self._compiled_cache:
            return self._compiled_cache[key]
        model = self.core.read_model(self.xml_path)
        model.reshape([ov.PartialShape([1, 3, h, w]), ov.PartialShape([1, 1, h, w])])
        compiled = self._compile(model)
        print_ov_io(compiled, f"LaMa (static {h}x{w}) @ {self.device}")
        self._compiled_cache[key] = compiled
        return compiled

    def inpaint(self, image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        img, msk, orig_hw = preprocess(image_rgb, mask)
        h, w = img.shape[1], img.shape[2]
        image_in = img[None].astype(np.float32)   # (1,3,H,W)
        mask_in = msk[None].astype(np.float32)    # (1,1,H,W)

        compiled = self._dynamic
        try:
            if compiled is None:
                compiled = self._compiled_for(h, w)
            # Positional feed -> no hard-coded input names.
            result = compiled([image_in, mask_in])
            out = result[compiled.output(0)]
        except Exception as ex:  # noqa: BLE001 - dynamic path may reject this size
            print(f"[LaMa-OV] dynamic inference failed for {h}x{w} ({ex}); "
                  "retrying with static-shape compile.")
            self._dynamic = None
            compiled = self._compiled_for(h, w)
            result = compiled([image_in, mask_in])
            out = result[compiled.output(0)]

        return postprocess(out[0], orig_hw)
