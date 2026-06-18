"""
Gradio demo (Step 4) for SAM3 + LaMa text-prompted object removal.

Upload an image, type the name of the object to remove, optionally switch to
the OpenVINO backend, and get back the cleaned image, a SAM3 mask preview and
a benchmark report.

Run with:
    python -m demo.app
"""

import os

# Set BEFORE importing gradio. This keeps the demo fully local and offline:
#   * GRADIO_ANALYTICS_ENABLED=False  -> no telemetry / outbound calls.
#   * NO_PROXY includes localhost     -> Gradio's startup self-check (an HTTP
#     GET to 127.0.0.1) bypasses any corporate HTTP(S) proxy, so it succeeds
#     and Gradio never tries to open a public `share` tunnel. The share tunnel
#     downloads the `frpc` binary, which corporate EDR/antivirus (e.g.
#     CrowdStrike) quarantines as malicious. We never use it.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
_no_proxy = os.environ.get("NO_PROXY", "")
for _host in ("localhost", "127.0.0.1"):
    if _host not in _no_proxy:
        _no_proxy = f"{_no_proxy},{_host}" if _no_proxy else _host
os.environ["NO_PROXY"] = _no_proxy
os.environ["no_proxy"] = _no_proxy

import gc

import gradio as gr

from demo import config
from demo.common import ObjectNotFoundError, format_benchmark
from demo.pipeline import ObjectRemovalPipeline

# Only ONE pipeline is kept in memory at a time. Loading a second backend
# (e.g. switching PyTorch <-> OpenVINO) would hold two full model stacks in RAM
# at once; on a machine with little free RAM that exhausts memory and causes
# "Unable to allocate ... array" errors mid-inference. So when the requested
# backend/device changes we release the previous pipeline before loading.
_CURRENT = {"key": None, "pipeline": None}


def get_pipeline(backend: str, device: str) -> ObjectRemovalPipeline:
    key = (backend, device if backend == "openvino" else "CPU")
    if _CURRENT["key"] != key:
        if _CURRENT["pipeline"] is not None:
            print(f"[app] releasing pipeline {_CURRENT['key']} to free memory ...")
            _CURRENT["pipeline"] = None
            _CURRENT["key"] = None
            gc.collect()
        print(f"[app] loading pipeline backend={backend} device={key[1]} ...")
        _CURRENT["pipeline"] = ObjectRemovalPipeline(backend=backend, device=key[1])
        _CURRENT["key"] = key
    return _CURRENT["pipeline"]


def remove_object(image, prompt, use_openvino, device, dilate):
    if image is None:
        raise gr.Error("Please upload an image first.")
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a text prompt describing the object to remove.")

    backend = "openvino" if use_openvino else "pytorch"
    try:
        pipeline = get_pipeline(backend, device)
    except Exception as e:  # noqa: BLE001 - surface load errors in the UI
        raise gr.Error(f"Failed to load models: {e}")

    try:
        result, preview, benchmark = pipeline.run(
            image, prompt.strip(), dilate_px=int(dilate)
        )
    except ObjectNotFoundError as e:
        return image, None, f"No object found for prompt '{prompt}'.\n\n{e}"
    except ValueError as e:
        return image, None, f"Error: {e}"
    except MemoryError:
        # numpy's _ArrayMemoryError subclasses MemoryError.
        return image, None, (
            "Out of memory while running the model.\n"
            "Tips: close other apps to free RAM, use a smaller image, or stick to\n"
            "a single backend per session (avoid switching PyTorch <-> OpenVINO)."
        )
    finally:
        gc.collect()

    return result, preview, format_benchmark(benchmark)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="SAM3 + LaMa Object Removal") as demo:
        gr.Markdown(
            "# SAM3 + LaMa Object Removal\n"
            "Upload an image, type the object you want to erase (e.g. `cat`, "
            "`person`, `car`). SAM3 finds it, LaMa fills the background."
        )
        with gr.Row():
            with gr.Column():
                in_image = gr.Image(label="Input image", type="numpy")
                in_prompt = gr.Textbox(label="Text prompt", placeholder="e.g. cat")
                with gr.Row():
                    in_ov = gr.Checkbox(label="Use OpenVINO", value=False)
                    in_device = gr.Dropdown(
                        label="OpenVINO device",
                        choices=["AUTO", "CPU", "GPU"],
                        value="AUTO",
                    )
                in_dilate = gr.Slider(
                    label="Mask dilation (px)", minimum=0, maximum=50, step=1, value=15
                )
                run_btn = gr.Button("Remove object", variant="primary")
            with gr.Column():
                out_image = gr.Image(label="Result (object removed)", type="numpy")
                out_preview = gr.Image(label="SAM3 mask preview", type="numpy")
                out_bench = gr.Textbox(label="Benchmark", lines=9)

        run_btn.click(
            fn=remove_object,
            inputs=[in_image, in_prompt, in_ov, in_device, in_dilate],
            outputs=[out_image, out_preview, out_bench],
        )

        # Prefill with a bundled test image if present.
        sample = config.TEST_IMAGES_DIR / "cat_remote.jpg"
        if sample.exists():
            gr.Examples(
                examples=[[str(sample), "cat", False, "AUTO", 15]],
                inputs=[in_image, in_prompt, in_ov, in_device, in_dilate],
            )
    return demo


def main() -> None:
    config.check_paths(require_lama_ckpt=True)
    demo = build_ui()
    # share=False guarantees the public-tunnel `frpc` binary is never
    # downloaded (avoids the CrowdStrike / EDR quarantine). This is a local
    # demo, so binding to 127.0.0.1 is all we need.
    demo.launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()
