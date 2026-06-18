"""
SAM3 text-prompted segmentation backend (PyTorch native + OpenVINO).

Both backends expose the same ``segment(image, prompt)`` method and return a
single merged binary mask (all detected instances OR-ed together), the number
of detected objects, their scores, and the segmentation time.
"""

from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from demo import config
from demo.common import Timer, resolve_device
from demo.sam3_env import setup_sam3_env


def _to_pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    return Image.fromarray(arr).convert("RGB")


def _merge_masks(state: Dict):
    """Merge SAM3 per-instance masks into one HxW boolean array.

    ``state['masks']`` is a torch bool tensor of shape (num_obj, 1, H, W).
    Returns (merged_mask[HxW] or None, num_objects, scores list).
    """
    masks = state.get("masks")
    scores = state.get("scores")
    num = 0 if masks is None else int(masks.shape[0])
    score_list: List[float] = []
    if scores is not None and num > 0:
        score_list = [float(s) for s in scores.detach().cpu().reshape(-1).tolist()]
    if num == 0:
        return None, 0, score_list
    merged = masks.squeeze(1).any(dim=0).detach().cpu().numpy().astype(bool)
    return merged, num, score_list


class Sam3Segmenter:
    """SAM3 segmenter. ``backend`` is 'pytorch' or 'openvino'."""

    def __init__(self, backend: str = "pytorch", device: str = "AUTO",
                 confidence: float = config.SAM3_CONFIDENCE):
        setup_sam3_env()
        self.backend = backend.lower()
        self.confidence = confidence
        if self.backend == "pytorch":
            self.device_label = "CPU"
            self._init_pytorch()
        elif self.backend == "openvino":
            self._init_openvino(device)
        else:
            raise ValueError(f"Unknown SAM3 backend: {backend}")

    # ----------------------------- PyTorch ----------------------------- #
    def _init_pytorch(self) -> None:
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        print("[SAM3] loading PyTorch model on CPU ...")
        model = build_sam3_image_model(
            bpe_path=str(config.BPE_PATH),
            device="cpu",
            eval_mode=True,
            checkpoint_path=str(config.SAM3_CHECKPOINT),
            load_from_HF=False,
            enable_inst_interactivity=True,
            compile=False,
        )
        model.float()  # checkpoint stores bf16 weights; cast to fp32 for CPU
        self.processor = Sam3Processor(model, device="cpu", confidence_threshold=self.confidence)
        print("[SAM3] PyTorch model ready.")

    # ----------------------------- OpenVINO ---------------------------- #
    def _init_openvino(self, device: str) -> None:
        import openvino as ov
        from ov_sam3_helper import OVSam3Processor
        from sam3.model.tokenizer_ve import SimpleTokenizer

        core = ov.Core()
        self.device_label = resolve_device(device)
        print(f"[SAM3] compiling OpenVINO models on '{self.device_label}' ...")
        ovd = config.OV_MODELS_DIR

        def compile_one(name, required=True):
            path = ovd / name
            if not path.exists():
                if required:
                    raise FileNotFoundError(f"Missing SAM3 OV model: {path}")
                return None
            try:
                return core.compile_model(str(path), self.device_label)
            except Exception as ex:  # noqa: BLE001 - fall back to CPU on driver issues
                if self.device_label != "CPU":
                    print(f"[SAM3] compile of {name} on '{self.device_label}' failed "
                          f"({ex}); falling back to CPU.")
                    self.device_label = "CPU"
                    return core.compile_model(str(path), "CPU")
                raise

        ov_image_encoder = compile_one("image_encoder.xml")
        ov_text_encoder = compile_one("text_encoder.xml")
        ov_transformer_encoder = compile_one("transformer_encoder.xml")
        ov_decoder = compile_one("decoder.xml")
        ov_scoring = compile_one("scoring.xml")
        ov_seg_head = compile_one("segmentation_head.xml")
        ov_geo_projections = compile_one("geo_projections.xml", required=False)
        ov_geo_cross_attn = compile_one("geo_cross_attn.xml", required=False)
        ov_sam1_feature_prep = compile_one("sam1_feature_prep.xml", required=False)
        ov_prompt_encoder = compile_one("sam2_prompt_encoder.xml", required=False)
        ov_mask_decoder = compile_one("sam2_mask_decoder.xml", required=False)

        tokenizer = SimpleTokenizer(bpe_path=str(config.BPE_PATH))
        geo_cfg = ovd / "geo_config.json"
        sam1_cfg = ovd / "sam1_config.json"

        self.processor = OVSam3Processor(
            ov_image_encoder=ov_image_encoder,
            ov_text_encoder=ov_text_encoder,
            ov_transformer_encoder=ov_transformer_encoder,
            ov_decoder=ov_decoder,
            ov_scoring=ov_scoring,
            ov_seg_head=ov_seg_head,
            tokenizer=tokenizer,
            ov_prompt_encoder=ov_prompt_encoder,
            ov_mask_decoder=ov_mask_decoder,
            ov_geo_projections=ov_geo_projections,
            ov_geo_cross_attn=ov_geo_cross_attn,
            geo_config_path=str(geo_cfg) if geo_cfg.exists() else None,
            ov_sam1_feature_prep=ov_sam1_feature_prep,
            sam1_config_path=str(sam1_cfg) if sam1_cfg.exists() else None,
            confidence_threshold=self.confidence,
            max_boxes=10,
        )
        print(f"[SAM3] OpenVINO models ready on '{self.device_label}'.")

    # ------------------------------- API ------------------------------- #
    def segment(self, image, prompt: str) -> Dict:
        """Run text-prompted segmentation.

        Returns a dict with keys:
            mask:    HxW bool numpy array (merged) or None if nothing found
            count:   number of detected instances
            scores:  list of per-instance confidence scores
            time_ms: segmentation time in milliseconds
        """
        pil = _to_pil(image)
        with Timer() as t:
            state = self.processor.set_image(pil)
            self.processor.reset_all_prompts(state)
            state = self.processor.set_text_prompt(prompt=prompt, state=state)
        merged, num, scores = _merge_masks(state)
        return {"mask": merged, "count": num, "scores": scores, "time_ms": t.ms}
