# Project Agamotto

**Satellite road extraction and route analysis for disaster-relief planning**

Project Agamotto is a computer-vision prototype that segments roads in satellite imagery, compares predicted roads with a flood mask, and finds a pixel-level route across the predicted road network. The project is delivered as a Streamlit application backed by a PyTorch U-Net model.

> **Repository status:** the source code does not include a trained checkpoint or a Python dependency manifest. Follow the setup instructions below and provide a compatible `best_model.pth` checkpoint before using the application.

## Contents

- [Capabilities](#capabilities)
- [How the pipeline works](#how-the-pipeline-works)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Model checkpoint](#model-checkpoint)
- [Run the application](#run-the-application)
- [Using the application](#using-the-application)
- [Training](#training)
- [Batch evaluation](#batch-evaluation)
- [Deployment notes](#deployment-notes)
- [Known limitations](#known-limitations)

## Capabilities

- Predict a binary road mask from one or more RGB satellite tiles.
- Tile large images into overlapping model inputs and blend predictions across overlaps.
- Adjust the road-confidence threshold and optionally close small gaps in the predicted mask.
- View the source tile, binary mask, and road overlay together, and download each mask as a PNG.
- Compare predicted roads with an optional flood mask, view flooded and usable road segments, and calculate the share of predicted road pixels that remain unflooded.
- Find a shortest pixel route between selected image coordinates using the predicted road mask, then display the route on the source image.
- Download multiple predicted masks together as a ZIP archive.

## How the pipeline works

```mermaid
flowchart LR
    A[Satellite RGB tile] --> B[Pad and split into 512 x 512 tiles]
    B --> C[U-Net with ResNet-34 encoder]
    C --> D[Stitch tile probabilities]
    D --> E[Confidence threshold]
    E --> F[Optional morphological closing]
    F --> G[Road mask and overlay]
    G --> H[Optional flood comparison]
    G --> I[Optional shortest-path search]
```

The predictor normalizes image channels with ImageNet mean and standard deviation, runs the model on **512 × 512** tiles, and uses a **64-pixel overlap** when an image exceeds a tile dimension. Images smaller than a tile are padded at the bottom and right with reflected borders. Overlapping probabilities are averaged, then converted to an 8-bit mask using the selected threshold. White (`255`) denotes predicted road; black (`0`) denotes background. Gap repair, when enabled, applies a 7 × 7 elliptical morphological-closing operation.

The road-coverage percentage is the proportion of mask pixels classified as road. Flood analysis separately reports the proportion of predicted-road pixels not classified as flooded. The path search snaps each chosen endpoint to its nearest predicted road pixel, searches eight-connected pixels, and permits a higher-cost fallback across gaps when the white-road network is disconnected. Reported distances are in image pixels, not metres or travel time.

## Repository structure

| File | Purpose |
| --- | --- |
| `streamlitapp.py` | Streamlit user interface for inference, flood comparison, route search, and downloads. |
| `inference.py` | Tiled inference, image normalization, thresholding, mask post-processing, and overlays. |
| `model.py` | U-Net model factory using a ResNet-34 encoder. |
| `flooded_road.py` | Flood-mask interpretation, usable-road percentage, and flood overlay generation. |
| `graph.py` | Road-pixel endpoint snapping and A* route search. |
| `dataset.py` | PyTorch dataset and augmentation/normalization transforms for training. |
| `train.py` | Training and validation loop; writes `best_model.pth` when validation IoU improves. |
| `test.py` | Batch inference and overlay generation for the hidden-test directory layout. |
| `dataset_inspection.py` | Dataset inspection helper. |

## Requirements

- Python **3.10 or later**.
- A compatible trained PyTorch checkpoint (`best_model.pth`) for inference.
- CPU is supported. CUDA is selected automatically when PyTorch detects a compatible CUDA device.

The repository currently has no `requirements.txt` or `pyproject.toml`. The application uses Streamlit, PyTorch, `segmentation-models-pytorch`, Albumentations, OpenCV, NumPy, Pillow, and SciPy. Training additionally uses scikit-learn and tqdm.

## Installation

Run the commands from the repository root.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit torch torchvision segmentation-models-pytorch albumentations opencv-python-headless numpy pillow scipy
```

For training, install its additional packages:

```powershell
python -m pip install scikit-learn tqdm
```

### macOS or Linux

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install streamlit torch torchvision segmentation-models-pytorch albumentations opencv-python-headless numpy pillow scipy
```

For training, install its additional packages:

```bash
python -m pip install scikit-learn tqdm
```

PyTorch installation options vary by operating system and hardware. If the default `torch` installation does not match your CPU/CUDA setup, use the installation command recommended by the official PyTorch installer for your environment.

## Model checkpoint

The app looks for `best_model.pth` in the repository root. That file is ignored by `.gitignore`, so it is not present in a normal clone and will not be committed by default. Put a compatible checkpoint at that path before launching, or upload a `.pth`/`.pt` checkpoint using the **Model & Post-Processing** sidebar control.

The checkpoint must contain a PyTorch state dictionary for the architecture created in `model.py`: a one-channel segmentation U-Net with a ResNet-34 encoder and three-channel input. The model factory initializes the encoder with ImageNet weights before loading the checkpoint; the first startup may need network access to obtain those encoder weights if they are not cached locally. Use only model files from a trusted source.

## Run the application

From the repository root, with the virtual environment active and the checkpoint available:

```bash
python -m streamlit run streamlitapp.py
```

Streamlit prints a local URL (normally `http://localhost:8501`) in the terminal. Open it in a browser. The model is cached as a Streamlit resource so it is reused across reruns in the same app process.

## Using the application

1. Start the app and wait for the model checkpoint to load.
2. In **Model & Post-Processing**, keep the default checkpoint or upload a compatible `.pth`/`.pt` file.
3. Choose a confidence threshold between **0.10 and 0.90**. The default is **0.50**. Higher values generally produce fewer predicted road pixels; lower values generally produce more.
4. Leave **Enable Gap Repair** on to apply morphological closing, or turn it off to use the thresholded mask directly.
5. Upload one or more satellite images in PNG or JPEG format. For flood comparison, upload one satellite image and its corresponding flood mask in the optional flood-mask field. Both images must have matching dimensions.
6. Review the original tile, predicted mask, road overlay, and road-coverage figure. When a flood mask is supplied, the app also shows the flood overlay and the percentage of predicted road pixels that are not flooded.
7. Enter start and end coordinates in image pixels and select **Find Shortest Path**. Coordinates are zero-based, with `(0, 0)` at the top-left. The endpoints are snapped to the nearest predicted road pixels.
8. Download each mask individually. When more than one prediction succeeds, use **Download All Predicted Masks (ZIP)** for a bundle.

The user interface currently accepts `.png`, `.jpg`, and `.jpeg` uploads. It converts uploaded images to RGB before inference and writes predicted masks as PNG files.

## Training

`train.py` expects paired images and masks in these directories, relative to the current working directory:

```text
ML-M1_road_tiles/
├── images/
│   ├── tile_001.jpg
│   └── ...
└── masks/
    ├── tile_001.png
    └── ...
```

Image and mask files are paired by filename stem, so `tile_001.jpg` and `tile_001.png` form one pair. Masks are read as grayscale and binarized at a value greater than 127. The training script uses an 80/20 train-validation split (`random_state=42`), batch size 8, 20 epochs, learning rate `1e-4`, AdamW, and an equal weighted combination of binary cross-entropy and Dice loss. It reports validation IoU and F1 and saves the best checkpoint as `best_model.pth` in the current directory when validation IoU improves.

Start training from the repository root:

```bash
python train.py
```

Training requires the dataset to be present locally. Dataset and checkpoint files are excluded by `.gitignore`, so manage their storage and transfer separately from the source repository.

## Batch evaluation

`test.py` expects the following directory layout:

```text
ML-M1_hidden_test/
├── tiles/
│   └── test_004.jpg
└── flood/
    └── test_004_flood.png
```

Both `tiles/` and `flood/` directories must exist. Flood masks are optional per image, but when supplied they are paired by filename stem; an optional `_flood` suffix is removed from the flood-mask stem. Results are written under `outputs/`, preserving the tile subdirectory structure and using PNG files. `outputs/` is ignored by Git.

Run evaluation from the repository root after installing training/evaluation dependencies and placing the checkpoint at `best_model.pth`:

```bash
python test.py
```

## Deployment notes

This project currently exposes a **Streamlit application**, not a separate REST/JSON API service. For a hosting platform, configure the service to install the application dependencies and start Streamlit bound to all network interfaces on the port supplied by the platform. Ensure that the trained checkpoint is available to the running service: the repository's `.gitignore` excludes `.pth` and `.pt` files, and the application currently expects a local checkpoint file or a checkpoint uploaded through the UI.

For reliable deployments, add a reviewed, pinned dependency manifest and document the checkpoint's source, version, and compatibility with the model architecture. Large checkpoints and datasets should be stored and transferred using an intentional artifact-storage workflow rather than accidentally committed to Git.

## Known limitations

- Predictions depend on the quality and domain match of the supplied trained checkpoint; no checkpoint is bundled in this repository.
- CPU inference can be slow, especially for large images that require many overlapping tiles.
- Flood analysis compares raster pixels only. It does not estimate flood depth, road condition, vehicle accessibility, travel time, or geographic distance.
- Path finding operates on the predicted mask and image coordinates. It is not map-aware and does not use road direction, turn restrictions, georeferencing, or traffic data.
- A disconnected road mask triggers a penalized fallback that can cross background pixels; inspect the returned route overlay before relying on it.
- The current repository does not declare pinned dependency versions, provide an automated deployment manifest, or include a test suite configuration.
- A separate HTTP API, authentication layer, and persistent job queue are not implemented.

## License and attribution

No license file is included in the repository. Confirm the project's intended license and the usage rights for model weights and training data before redistributing or deploying them.
