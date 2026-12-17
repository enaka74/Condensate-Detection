# Condensate-Detection

Python scripts for detecting condensates (blob-like objects) in fluorescence microscopy images using edge-based thresholding, then exporting measurements such as area, equivalent diameter, and eccentricity.

## Water-in-oil droplets: FAM condensates + Cy5 time series

A new, separate pipeline handles ND2 time lapse, multiple XY positions and Z planes, reading **one acquisition frame at a time**. By default it independently detects Cy5 regions, matches them one-to-one to FAM regions, finds the summit of each smoothed Cy5 brightness mound, and fits radii to FAM contours with those centers held fixed. Smoothing uses sigma = max(1 µm, 0.25 × Cy5 equivalent radius), with labeled-neighbor suppression and subpixel peak refinement. Center QC and a comparison with the former Cy5 contour centers are saved; set `circle_center_method="contour"` to reproduce that former method. BF radius contours remain optional. It fits circular droplet masks once, shrinks overlapping circles by a common radius factor (at most 10%) or excludes both members of impossible pairs, and measures FAM puncta and Cy5 in exactly the same masks at every timepoint; and writes results incrementally to a selected Google Drive folder in Colab.

- [Local Mac instructions: first XY, first 10 timepoints, streamed reads](docs/LOCAL_MAC_JA.md)
- Local run + per-droplet plots: `python run_local_droplets.py /path/to/file.nd2` (provisional middle Z; use `--preview-z` to inspect focus).
- [Open in Colab](https://colab.research.google.com/github/enaka74/Condensate-Detection/blob/feat/droplet-timeseries/notebooks/droplet_analysis_colab.ipynb)
- [Japanese instructions and measurement definitions](docs/DROPLETS_JA.md)
- CLI: `python droplet_analysis.py input.nd2 --config droplet_config.json --output results`
- Install **`requirements-droplets.txt`** in a separate environment for this pipeline.

By default, Z planes are analyzed independently. Optional **BF focus selection per timepoint and droplet** keeps a fixed reference mask and ID while choosing a measured Z. The two-pass reader scans Z sequentially, then rereads only distinct selected planes; each droplet is quantified once per timepoint. Sample labels can group several XY fields. Focus decisions, candidate scores and processing timings are saved. See [autofocus and sample grouping](docs/LOCAL_MAC_JA.md).

```bash
python run_local_droplets.py /path/to/new_data.nd2 \
  --config droplet_focus_4xy.json --first 3
```

This example maps XY 0/1 to Sample1 and XY 2/3 to Sample2. Use `--first all` for every timepoint. BF autofocus is a boundary-sharpness heuristic: inspect the selected BF/FAM images before interpreting results. Counts remain 2D, **not 3D counts**, and must not be summed across Z. Apparent spot size is not a calibrated physical particle diameter. The legacy scripts below remain unchanged.

## 1) Input

This repository provides two pipelines: **ND2** and **TIFF**.

- ND2 input (Nikon `.nd2`)
  - `edgeDetect_noSegmentation.py` (no watershed)
  - `edge_detectCondensates.py` (with watershed)
- TIFF input (`.tif` / `.tiff`)
  - `forTifs/tif_edgeDetect_noSegmentation.py` (no watershed)
  - `forTifs/tif_edge_detectCondensates.py` (with watershed)

### Format notes

- ND2 scripts read files directly via `ND2Reader(fn)`, so **ND2 → TIFF conversion is not required**.
- TIFF scripts read via `imageio.imread(fn)`, so any image that your `imageio` backend can decode as TIFF can be processed.

## 2) Output

Each run mainly generates the following under `_figs/`:

- `*_data.csv`: per-object measurements
  - Label
  - Areas (pix^2)
  - Mean Intensity
  - Equivalent Diameter (micron)
  - Eccentricity
  - BBox coords (pix)
- `*_compimg.png`: diagnostic overlay image (red boundaries + label IDs)
- `*_runvalues.csv`: run parameters (threshold mode, sigma, scale, etc.)

## 3) Minimal commands

### Single file

- ND2 (no watershed)
```bash
python edgeDetect_noSegmentation.py path/to/image.nd2
```

- ND2 (with watershed)
```bash
python edge_detectCondensates.py path/to/image.nd2
```

- TIFF (no watershed)
```bash
python forTifs/tif_edgeDetect_noSegmentation.py path/to/image.tif
```

- TIFF (with watershed)
```bash
python forTifs/tif_edge_detectCondensates.py path/to/image.tif
```

### 8 random files from a folder

- ND2 batch:
```bash
bash runDetectRandom8files_condensates.sh
```

- TIFF batch (with caveat):
```bash
bash forTifs/runt_DetectRandom8files_condensates.sh
```

> Note: `forTifs/runt_DetectRandom8files_condensates.sh` currently uses `ls *.nd2`, which is inconsistent for TIFF workflows. Update it to `*.tif`/`*.tiff` for TIFF batch runs.

## 4) Where key parameters are defined

All scripts define user-tunable parameters near the top of `main()`.

### Shared parameters (ND2 / TIFF)

- `dil_s`: dilation radius for binary mask (`morphology.disk(dil_s)`)
- `sigma_val`: Gaussian smoothing sigma
- `thresh`: threshold type (`'otsu'`, `'yen'`, `'tri'`)

### Watershed-only parameters

- `footprint=np.ones((30, 30))`: neighborhood for local maxima detection
- `min_s`: dilation size for peak merging (`morphology.disk(min_s)`)

### Pixel-to-micron scale

- ND2 scripts: auto-read from `img.metadata['pixel_microns']`
- TIFF scripts: manual constant `pix_micron = 0.070556640625` (must be adjusted to your microscope settings)

### Run logging

These values are saved to `*_runvalues.csv` for reproducibility.

## 5) Typical failure causes (dependencies, paths, formats)

### Missing dependencies

- `ModuleNotFoundError: nd2reader` for ND2 pipeline
- Missing packages such as `scikit-image`, `scipy`, `pandas`, `matplotlib`, `imageio`

### Path / working directory issues

- Running without an input argument exits immediately (`Need to specify file...`)
- Wrong relative path to input file
- Batch scripts rely on `ls *.xxx` in the current directory; running from the wrong directory can yield zero files

### File format / content issues

- Passing TIFF to ND2 script or ND2 to TIFF script
- ND2 code path uses `img[0]`, which is effectively a 2D-frame assumption for some ND2 layouts
- In TIFF scripts, incorrect `pix_micron` causes wrong micron-converted measurements

### Library compatibility issues

- The code uses older `scikit-image` call styles such as `binary_dilation(..., selem=...)`; newer versions may expect `footprint=`.

## Is ND2 → TIFF conversion required?

**No (not required).**

- ND2 scripts read `.nd2` directly with `ND2Reader`.
- Convert only if your workflow/tools require TIFF.

## Does JPEG2000 work?

**Conditionally, not guaranteed.**

- TIFF pipeline uses `imageio.imread(fn)`, so JPEG2000 (`.jp2`, etc.) only works if the runtime backend can decode it.
- This repository has no explicit JPEG2000-specific decoder configuration or tests.
- If decoding fails, convert to TIFF first.

## Dependencies

Use:

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install numpy pandas scipy scikit-image matplotlib imageio nd2reader gdown
```

## Google Colab: batch processing from a Drive folder link

Added helper script:

- `colab_drive_batch_runner.py`

It performs:

1. Download images from a Google Drive folder link (`gdown`)
2. Auto-select existing scripts by file extension
   - `.nd2` → ND2 scripts
   - `.tif/.tiff` → TIFF scripts
   - `.jp2/.j2k/.jpf/.jpx` → TIFF scripts (only if `imageio` can decode)
3. Copy `_figs` outputs to a Drive destination folder

### Minimal Colab usage

```bash
pip install -r requirements.txt
python colab_drive_batch_runner.py \
  --drive-folder-link "https://drive.google.com/drive/folders/<FOLDER_ID>" \
  --repo-root "/content/Condensate-Detection" \
  --mount-drive
```

With watershed:

```bash
python colab_drive_batch_runner.py \
  --drive-folder-link "https://drive.google.com/drive/folders/<FOLDER_ID>" \
  --repo-root "/content/Condensate-Detection" \
  --mount-drive \
  --watershed
```

Main options:

- `--download-dir`: local input download directory (default: `/content/condensate_input`)
- `--output-dir`: output destination (default: `/content/drive/MyDrive/condensate_outputs`)

> Note: JPEG2000 support is decoder-dependent in your environment. If reading fails, convert to TIFF.
