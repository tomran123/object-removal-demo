# SAM3 + LaMa Object Removal Demo

Text-prompted object removal: upload an image, type the name of an object
(e.g. `cat`, `person`, `car`), and the object is segmented by **SAM3** and
erased / inpainted by **LaMa**. Runs on **PyTorch (native)** or **OpenVINO**.

The pipeline is image-only (no video, no box/point prompts, no manual mask
drawing). If a prompt matches several objects, all their masks are merged.

## Pipeline

```
image + text prompt
        │
        ▼
   SAM3 (text → mask)         # all matching instances merged into one mask
        │
        ▼
   mask cleanup (dilation)    # repaint the thin halo around the object
        │
        ▼
   LaMa (inpaint)             # fill the masked region
        │
        ▼
   result image + mask preview + benchmark
```

## Requirements

Everything runs inside the existing Python 3.12 environment used for the
OpenVINO notebooks. Always invoke that interpreter explicitly:

```
C:\Users\cran\Code\openvino_notebooks\.venv312\Scripts\python.exe
```

Key packages (already installed): `torch` (CPU), `openvino`, `gradio`,
`opencv-python`, `omegaconf`, `kornia`, `pytorch-lightning`, plus SAM3's deps
(`timm`, `ftfy`, `iopath`, `einops`, `regex`).

> `numpy` must stay `< 2` (SAM3 requirement). Do not upgrade it.

SAM3 weights and OpenVINO IR are used **from the local `sam3/` folder** and are
never re-downloaded. `triton` is not required — a small stub is registered at
import time (CUDA-only dependency).

## One-time setup: download LaMa weights

The big-lama checkpoint (~380 MB) is fetched once into `demo/models/big-lama/`:

```powershell
& "C:\Users\cran\Code\openvino_notebooks\.venv312\Scripts\python.exe" -m demo.download_models
```

If the download fails, the script prints manual instructions (download
`big-lama.zip` and unzip it into `demo/models/big-lama/` so that
`demo/models/big-lama/models/best.ckpt` exists).

## Usage

Run all commands from the workspace root `c:\Users\cran\Code\object_removal`.

### Step 1 — LaMa only (image + mask → inpainted image)

```powershell
& "C:\Users\cran\Code\openvino_notebooks\.venv312\Scripts\python.exe" -m demo.test_lama
# OpenVINO backend:
& "C:\Users\cran\Code\openvino_notebooks\.venv312\Scripts\python.exe" -m demo.test_lama --openvino --device CPU
```
Optional: `--image <path> --mask <path>`. Saves `test_lama_*.png` in `demo/outputs/`.

### Step 2 — full pipeline, PyTorch

```powershell
& "C:\Users\cran\Code\openvino_notebooks\.venv312\Scripts\python.exe" -m demo.run_demo --image sam3/test_images/cat_remote.jpg --prompt cat
```

### Step 3 — full pipeline, OpenVINO

```powershell
& "C:\Users\cran\Code\openvino_notebooks\.venv312\Scripts\python.exe" -m demo.run_demo --image sam3/test_images/cat_remote.jpg --prompt cat --openvino --device CPU
```

`run_demo` options: `--prompt`, `--openvino`, `--device CPU|GPU|AUTO`,
`--dilate <px>` (mask dilation), `--confidence <0-1>` (SAM3 threshold).

### Step 4 — Gradio web demo

```powershell
& "C:\Users\cran\Code\openvino_notebooks\.venv312\Scripts\python.exe" -m demo.app
```
Then open the printed local URL. Upload an image, type a prompt, toggle
**Use OpenVINO**, pick a device, and click **Remove object**. The page shows the
result, the SAM3 mask preview, and the benchmark.

## Outputs

Every run saves the latest mask and result to:

- `demo/outputs/latest_mask.png`
- `demo/outputs/latest_result.png`

## Benchmark format

```
Backend: PyTorch / OpenVINO
Prompt: cat
Detected objects: 1
SAM3 segmentation time: xxx ms
Mask cleanup time: xxx ms
LaMa inpainting time: xxx ms
Total time: xxx ms
Device: CPU / GPU / AUTO
```

## Files

| File | Purpose |
|------|---------|
| `config.py` | Central paths, `sys.path` wiring, prerequisite checks |
| `download_models.py` | One-time big-lama checkpoint download |
| `sam3_env.py` | Triton stub + SAM3 path setup (import-time shim) |
| `sam3_segmenter.py` | `Sam3Segmenter` (PyTorch + OpenVINO) text → mask |
| `lama_inpainter.py` | `LamaInpainter` / `LamaInpainterOV` + IR conversion |
| `common.py` | Mask cleanup, I/O, device resolve, benchmark formatting |
| `pipeline.py` | `ObjectRemovalPipeline` (SAM3 + LaMa + benchmark) |
| `test_lama.py` | Step 1 standalone LaMa test |
| `run_demo.py` | Step 2/3 CLI runner |
| `app.py` | Step 4 Gradio web demo |

## Notes & troubleshooting

- **No object found**: SAM3 didn't detect the prompt above the confidence
  threshold. Try a simpler/different word or lower `--confidence`.
- **GPU / AUTO unavailable**: the OpenVINO device resolver automatically falls
  back to CPU and prints a notice.
- **First OpenVINO run is slow**: model compilation happens on first use; later
  runs are faster. Loaded pipelines are cached in the Gradio app.
- **Mask/image size mismatch**: handled internally — LaMa pads to a multiple of
  8 and crops back to the original size.
- The first PyTorch/OpenVINO SAM3 run on CPU takes tens of seconds; this is
  expected for the full SAM3 model on CPU.
