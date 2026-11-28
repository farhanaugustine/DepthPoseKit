# DepthPoseKit

DepthPoseKit is a local research application for **metric depth**, **object bounding boxes**, and **anatomical landmarks** in a single shared source-frame coordinate system. One frozen Apple **Depth Pro 2-S** encoder serves both the untouched upstream depth path and lightweight trainable geometry heads (an anchor-free box/keypoint proposal head plus a crop refiner).

> **Note on model weights:** No model weights or checkpoints are included in this repository. You download Apple's official Depth Pro 2-S weights directly from Hugging Face (governed by Apple's noncommercial research model license) and train or supply your own geometry heads. See [NOTICE](NOTICE) for full third-party and model-use terms.

---

## Requirements

| Requirement | Recommended | Notes |
| --- | --- | --- |
| **GPU** | NVIDIA GPU with CUDA 12.x (8 GB+ VRAM) | Auto-selected via `--device auto` (`cuda:0`). Runs Apple's frozen backbone in `bfloat16` on GPUs with BF16 support (RTX 30/40/50, A100, H100) and automatically falls back to `float32` on older CUDA GPUs. CPU and Apple Silicon (`--device mps`) also work, though slower. |
| **Operating System** | Linux or Windows 10/11 (macOS also supported) | Tested with local loopback web UI (`127.0.0.1`). |
| **Python** | 3.11 or newer | Use a fresh virtual environment (`venv` or `conda`). |
| **Git** | Any recent version | Required by `pip` when installing the `[depthpro2]` extra (`ml-depth-pro-2` from GitHub). |
| **Node.js / npm** | Handled automatically during `pip install` | `pyproject.toml` pulls `nodejs-wheel-binaries` (`>= 22.13`) automatically when building from source, so you do **not** need to pre-install Node.js or run `npm` manually. |
| **Tkinter** | Optional (`python3-tk` on Debian/Ubuntu) | Used only for the native **Browse** file-picker button in the browser app; you can always paste local paths directly. |

---

## Install and Run on Your Own GPU

### 1. Check your GPU driver

Confirm that your NVIDIA driver is installed and note the maximum supported CUDA version shown in the top-right corner of `nvidia-smi`:

```sh
nvidia-smi
```

Also verify Python 3.11+ and Git are on your `PATH`:

```sh
python --version
git --version
```

### 2. Create and activate an isolated Python environment

**Linux / macOS (`venv`):**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Windows PowerShell (`venv`):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

*(Conda alternative on Linux/Windows: `conda create -n depthposekit python=3.11 -y && conda activate depthposekit`.)*

### 3. Install CUDA-enabled PyTorch first (NVIDIA GPUs — important!)

On **Windows and Linux with an NVIDIA GPU**, install PyTorch (`>= 2.7`) and `torchvision` (`>= 0.22`) from the official PyTorch CUDA wheel index **before** installing DepthPoseKit. On Windows especially, skipping this step causes `pip` to install CPU-only PyTorch from PyPI. *(On macOS / Apple Silicon, skip Step 3 and go straight to Step 4.)*

Pick the CUDA wheel index matching your driver from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) (examples below):

**CUDA 12.8 (RTX 50 / Blackwell, RTX 30/40, recent drivers):**

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**CUDA 12.6 (widely compatible with CUDA 12.x drivers):**

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Verify that PyTorch sees your GPU before proceeding:

```sh
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', '| BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

You should see `CUDA available: True` and your GPU name.

### 4. Install DepthPoseKit and the upstream Depth Pro 2 runtime

No separate Node.js installation is required — `pip` automatically fetches `nodejs-wheel-binaries` (`>= 22.13`) into its isolated build environment and compiles the browser UI during installation. The `[depthpro2]` extra installs Apple's upstream `ml-depth-pro-2` runtime at its tested commit on **Windows, Linux, and macOS** *(the legacy `[apple]` alias is also supported)*:

```sh
git clone https://github.com/farhanaugustine/DepthPoseKit.git
cd DepthPoseKit

python -m pip install ".[depthpro2]"
```

*(If you prefer to build with your own system Node.js 22.13+ and `--no-build-isolation`, run `npm --prefix web ci && npm --prefix web run build` first.)*

> **Verify CUDA was preserved:** Run the check below after installation to confirm `depthposekit`, `depth_pro_2`, and CUDA PyTorch all import cleanly together:
>
> ```sh
> python -c "import torch, depth_pro_2, depthposekit; print('Ready! CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
> ```
>
> If `CUDA` flipped to `False`, reinstall the CUDA `torch` and `torchvision` wheels from Step 3 with `--force-reinstall --no-deps`.

---

## Download Apple's Base Depth Weights

DepthPoseKit uses Apple's official Depth Pro 2-S backbone (and optional focal-length estimator). Download them directly from Hugging Face into a local `weights/` folder (ignored by Git):

1. **Depth Pro 2-S checkpoint:** [huggingface.co/apple/DepthPro2-S](https://huggingface.co/apple/DepthPro2-S) (save as e.g. `weights/apple-s.safetensors`)
2. **Focal length estimator (optional):** [huggingface.co/apple/DepthPro2-focal](https://huggingface.co/apple/DepthPro2-focal) (save as e.g. `weights/apple-focal.safetensors`) — if you already know your camera's calibrated focal length in pixels, you can pass `--focal-px <value>` instead of downloading the focal estimator.

Before downloading or using Apple's weights, review [Apple's model license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL), which restricts the weights and covered derivatives to noncommercial scientific research and academic use.

---

## Launch the Local Browser App

Start the local server (binds strictly to `127.0.0.1` on port `8766` with a per-session local security token) and open the UI automatically:

```sh
depthposekit app
```

*(If `depthposekit` is not on your shell `PATH`, run `python -m depthposekit app`. Add `--no-open` on remote servers or `--port 8767` to change ports.)*

### End-to-End Workflow in the Browser UI

1. **Project:** Define a project name, animal/object class, ordered landmark names, skeleton connections, maximum instances per frame, and optional per-landmark OKS sigmas (or click **Use mouse template** for a 7-landmark starter schema). Click **Save project** to write `project.json`.
2. **Extract frames:** Point to a video or folder of videos and choose how many frames to sample per recording. By default, each recording is treated as an independent group and assigned to a single split (`train` / `val` / `test`, ~70/15/15 with 3+ groups; `train` / `val` with 2 groups; `train` with 1 group) so consecutive frames never leak across splits. If multiple files belong to the same session or subject, pass a JSON mapping relative video paths to group names.
3. **Annotate:** Choose a split, draw a box around each animal/object, and click landmarks in the displayed order (skip invisible landmarks). Saving an empty frame marks an explicit negative; unlabeled frames are skipped during training. You can also point directly at an existing image folder with optional `train/`, `val/`, and `test/` subdirectories.
4. **Fine-tune (on your GPU):** Select your `project.json`, annotated dataset directory, and local Apple Depth Pro 2-S weights. Optionally provide a starting geometry checkpoint (matching landmark names transfer their channels even if your schema changes). Leave **Device** as `auto` (uses `cuda:0`) or enter a specific GPU such as `cuda:1`. Only the lightweight box proposal and crop refiner heads are optimized; Apple's encoder and depth decoder stay frozen. If you also configure focal weights or a calibrated focal length in **Inference → Model setup**, the best checkpoint is packaged automatically for single-file inference.
5. **Results:** Load a training run folder to inspect loss curves, validation box/pose AP curves, per-landmark pixel error diagnostics, and held-out test metrics.
6. **Inference & Preview:** Select a packaged single-file inference checkpoint (or configure separate geometry + Apple S + focal weights in **Model setup**) and run on **One video** or **Folder export**. Open **Preview** to switch overlays (`pose`, `depth`, `combined`), change palettes, adjust opacity, and tune the **Depth color window** in meters (new previews cover at least 2–5 m; click **Full preview range** or **Expand preview to cover 2–5 m** on older exports).

Use **Save project** / **Load project** from any page to persist and restore your anatomical schema and workspace paths.

---

## Command-Line Workflow

Every step in the browser UI is also available from the CLI:

```sh
# 1. Create a project schema (defaults to the 7-landmark mouse template if --keypoints is omitted)
depthposekit init --name "Top-view mice" --out project.json

# 2. Sample frames split strictly by recording
depthposekit extract --source videos --out data --frames-per-video 24

# 3. Open the local annotator for your dataset
depthposekit annotate --project project.json --data data

# 4. Fine-tune the geometry heads on your GPU (Apple encoder stays frozen)
depthposekit train \
  --project project.json \
  --data data \
  --apple-weights weights/apple-s.safetensors \
  --out runs/experiment1 \
  --epochs 12 \
  --long-side 640 \
  --device auto

# 5. Package geometry + Apple S + focal into a single inference checkpoint
depthposekit package-model \
  --geometry runs/experiment1/best.safetensors \
  --apple-weights weights/apple-s.safetensors \
  --focal-weights weights/apple-focal.safetensors \
  --out runs/experiment1/best-inference.safetensors

# 6. Run GPU inference & export aligned CSVs, float32 depth arrays, and H.264 views
depthposekit preview \
  --source sample.mp4 \
  --model runs/experiment1/best-inference.safetensors \
  --out runs/preview \
  --device auto \
  --no-display \
  --interactive-preview
```

Useful CLI flags for `depthposekit preview`:

- Omit `--no-display` for a live desktop preview window (press **1** / **2** / **3** to switch views, **C** to cycle palettes, **Q** to quit).
- Pass a directory to `--source` to batch-export one output folder per video (each video starts a fresh 5-frame causal depth window).
- `--frames 90` tests the first 90 frames quickly; `--start-frame N` skips ahead.
- `--save-views none` skips rendering H.264 videos when you only need CSVs and depth arrays.
- `--dense-depth-csv` adds `depth-grid.csv.gz` with every depth pixel per frame.
- `--focal-px <float>` uses a calibrated camera focal length in source pixels instead of `--focal-weights`.

---

## GPU Performance, VRAM Tuning, and Troubleshooting

### Selecting a specific GPU

- CLI: pass `--device cuda:0`, `--device cuda:1`, `--device cpu`, or `--device mps` (Apple Silicon).
- Browser UI: set **Device** in **Inference → Export options** or **Fine-tune** (default `auto` picks `cuda:0` when CUDA is available, otherwise `cpu`).
- Environment variable: `CUDA_VISIBLE_DEVICES=1 depthposekit app` restricts the entire process to GPU 1.

### Managing GPU memory (VRAM)

- **Default resolution:** Training defaults to `--long-side 640`, and inference reads `long_side` from the checkpoint metadata (override at inference time with `--long-side 512` or `480`).
- **Running out of VRAM (`CUDA out of memory`)?** Lower `--long-side` (for example `512` or `448`) when training or previewing. Because the Apple encoder is frozen and runs under `torch.no_grad()`, VRAM scales primarily with image resolution and number of detected crops per frame.
- **Precision:** On NVIDIA GPUs supporting native BF16 (`torch.cuda.is_bf16_supported()`, e.g., RTX 30/40/50, A100, H100), Apple's frozen backbone runs in `bfloat16` automatically for speed and memory savings. Older CUDA GPUs automatically fall back to `float32`. The lightweight trainable geometry heads run in `float32`.

### Common Installation Issues

| Symptom | Cause & Fix |
| --- | --- |
| `torch.cuda.is_available()` is `False` on an NVIDIA machine | PyPI installed CPU-only PyTorch (very common on Windows). Reinstall PyTorch from the CUDA wheel index in Step 3 (`--index-url https://download.pytorch.org/whl/cu126` or `cu128`) and verify your NVIDIA driver with `nvidia-smi`. |
| `pip install ".[depthpro2]"` fails with `Cannot find command 'git'` | Install Git and make sure `git` is on your `PATH`, then re-run `pip install ".[depthpro2]"`. |
| `FileNotFoundError: Build the browser app using the README instructions.` | Likely installed with `--no-build-isolation` before building `web/`. Reinstall with `python -m pip install ".[depthpro2]"` (auto-builds via `nodejs-wheel-binaries`) or run `npm --prefix web ci && npm --prefix web run build` first. |
| **Browse** button says native file picker is unavailable on Linux | Install Tkinter (`sudo apt install python3-tk` on Debian/Ubuntu) or simply type/paste local file paths directly into the form fields. |
| `depthposekit: command not found` | Activate your virtual environment first, or launch with `python -m depthposekit app`. |
| Very slow inference or training | Confirm `Device` is `auto` or `cuda:0` (not `cpu`) and check `torch.cuda.is_available()`. On CPU, DepthPoseKit caps PyTorch CPU threads at 8. |

---

## Exported Files and Evaluation Metrics

### Inference exports

Each processed video writes:

- `boxes.csv`, `keypoints.csv`, and `depth.csv` — join geometry by `frame` and frame-local `detection_index`. Box and landmark coordinates are in **source pixels**; `keypoints.csv` includes the metric depth (in meters) sampled at each landmark; `depth.csv` logs the depth grid size, focal length, valid pixel count, and depth summary.
- `depth-grid.csv.gz` *(optional, via `--dense-depth-csv` or **Full depth grid CSV**)* — compressed full metric depth grid per frame.
- `predictions.jsonl` and `depth/*.npy` — frame-aligned structured predictions and raw float32 metric depth arrays in meters.
- `pose.mp4`, `depth.mp4`, `combined.mp4`, and optional `interactive.mp4` — H.264 (`+faststart`) visualizations.

Video inference processes each stream with an unbuffered 5-frame causal window (current frame + up to 4 earlier frames).

### Training and evaluation metrics

Each training run writes `last.safetensors`, `best.safetensors`, `metrics.csv`, `metrics.jsonl`, `losses.png`, `bbox-ap.png`, `pose-ap.png`, `validation-diagnostics.json`, and `test.json`:

- **Checkpoint selection:** Highest mean available validation box and pose **mAP50–95** using ranked detection scores, one-to-one matching, and 101-point interpolated recall ([COCO evaluator reference](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)).
- **Box vs. pose matching:** Box AP uses IoU; pose AP uses OKS over annotated landmarks with project-specific sigmas (default `0.10` per landmark; always report your sigmas in comparisons) and reference box area.
- **Operating-point diagnostics:** Precision, recall, and `validation-diagnostics.json` pixel errors use confidence `>= 0.15` and `0.50` IoU/OKS matching; PCK@5% is normalized by each reference box's diagonal.
- **Depth benchmark note:** Box and pose validation scores measure 2D geometry agreement with your annotations. Evaluating metric depth accuracy in meters requires independent distance ground truth (for example, a calibrated reference depth sensor or targets at known distances).

---

## Development and Tests

Run the unit test suite from the repository root:

```sh
python -m unittest discover -s tests -v
```

Rebuild the web UI after editing files in `web/src/`:

```sh
npm --prefix web run build
```

---

## Licenses and Attribution

- **DepthPoseKit original source code:** Released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for model-use and third-party terms.
- **No model weights provided:** Users are expected to obtain Apple's Depth Pro 2 weights separately and adhere to Apple's research license terms.
- **Web UI shell:** Adapted from Meta's open-source Astryx (`@astryxdesign`) `shell-side-nav` template, retaining upstream attribution in `web/src/Workspace.jsx`; Astryx packages remain under their own licenses.
- **Apple Depth Pro 2:** Upstream runtime and model weights are obtained separately from Apple and governed by [Apple's code license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE) and [Apple's noncommercial research model license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL).
- **MARS dataset reference:** Segalin et al., *The Mouse Action Recognition System (MARS)* ([MARS dataset](https://neuroethology.github.io/MARS/dataset.html), CC BY-NC 4.0).
