# Object Removal Demo — SAM3 + LaMa

Text-prompted object removal: upload an image, type the name of an object
(e.g. `cat`, `person`, `car`), and it is segmented by **SAM3** and erased /
inpainted by **LaMa**. Runs on **PyTorch** or **OpenVINO**, with a CLI and a
Gradio web UI.

The application code lives in [`demo/`](demo/). See
**[demo/README.md](demo/README.md)** for full setup and usage instructions.

## What this does

```
image + text prompt  ->  SAM3 (text -> mask)  ->  mask cleanup  ->  LaMa (inpaint)  ->  result
```

- Merges all matching instances into one mask.
- Mask dilation to remove edge residue.
- Per-stage benchmark (SAM3 / cleanup / LaMa / total) on CPU / GPU / AUTO.

## Not included in this repository

Large model weights and the upstream SAM3 / LaMa source trees are **not**
committed (they are multiple GB and have their own licenses):

- SAM3 checkpoint and OpenVINO IR
- LaMa `big-lama` checkpoint (auto-downloaded by `python -m demo.download_models`)

See [demo/README.md](demo/README.md) for how to obtain them and how the demo
expects the folders to be laid out.

## Quick start

```powershell
# from the workspace root, using your Python environment
python -m demo.download_models          # one-time: fetch LaMa weights
python -m demo.run_demo --image <img> --prompt cat            # PyTorch
python -m demo.run_demo --image <img> --prompt cat --openvino # OpenVINO
python -m demo.app                       # Gradio web UI
```
