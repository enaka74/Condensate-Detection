# Condensate-Detection

Python tools for detecting condensates (blob-like fluorescent objects) in microscopy images. The repository now has one shared implementation, `condensate_detection.py`, plus the original script names as backward-compatible wrappers.

## Supported inputs

- Nikon ND2: `.nd2`
- TIFF-like images: `.tif`, `.tiff`
- JPEG2000-like images: `.jp2`, `.j2k`, `.jpf`, `.jpx` when the installed `imageio` backend can decode them

ND2 files are read directly; ND2-to-TIFF conversion is not required.

## Main commands

### Unified CLI

```bash
python condensate_detection.py path/to/image.nd2
python condensate_detection.py path/to/image.tif --pix-micron 0.070556640625
python condensate_detection.py path/to/image.nd2 --watershed
```

### Backward-compatible wrappers

```bash
python edgeDetect_noSegmentation.py path/to/image.nd2
python edge_detectCondensates.py path/to/image.nd2
python forTifs/tif_edgeDetect_noSegmentation.py path/to/image.tif --pix-micron 0.070556640625
python forTifs/tif_edge_detectCondensates.py path/to/image.tif --pix-micron 0.070556640625
```

The watershed wrappers automatically pass `--watershed` to the shared pipeline.

## Common options

```text
--watershed                 Split nearby objects with marker watershed
--output-dir _figs          Output directory
--clear-output              Remove the output directory before this run
--sigma 2.5                 Gaussian smoothing sigma
--threshold otsu            Edge threshold: otsu, yen, or tri
--dilation-radius 5         Disk radius for binary dilation after edge filling
--watershed-footprint 30    Square footprint size for local peak detection
--peak-merge-radius 20      Disk radius for merging nearby watershed peaks
--pix-micron VALUE          Pixel size in microns; overrides metadata/defaults
--channel INDEX             Channel index for multichannel arrays
--z-index INDEX             Z/slice index for stacks
--frame-index INDEX         ND2/time-series frame index, default 0
```

## Output

Each run writes the following files under `_figs/` by default:

- `*_data.csv`: per-object measurements
  - Label
  - Areas (pix^2)
  - Mean Intensity
  - Equivalent Diameter (pix)
  - Eccentricity
  - Centroid row/col (pix)
  - BBox coords (pix)
  - Area (micron^2), when pixel size is known
  - Equivalent Diameter (micron), when pixel size is known
- `*_compimg.png`: diagnostic overlay image with red boundaries and label IDs
- `*_runvalues.csv`: parameters and selected image-plane metadata

For ND2 input, the pipeline tries to read `pixel_microns` from ND2 metadata. For TIFF/JPEG2000 input, pass `--pix-micron` when micron-based measurements are needed.

## Algorithm summary

The default segmentation path is intentionally close to the original pipeline:

1. Convert the selected image plane to floating point for processing.
2. Gaussian smooth the image.
3. Compute Sobel edge magnitude.
4. Threshold edges with Otsu, Yen, or Triangle thresholding.
5. Skeletonize the edge mask.
6. Fill holes.
7. Binary open and dilate the mask.
8. Label connected components.

With `--watershed`, the mask from steps 1-7 is kept, but labels are split by a marker watershed. Bright intensity peaks inside the mask are found with `peak_local_max`, nearby peaks are merged, and watershed is run on negative smoothed intensity so bright condensate centers act as basins.

Major changes from the original scripts:

- One shared implementation prevents ND2/TIFF script drift.
- Modern `scikit-image` `footprint=` calls replace deprecated `selem=` calls.
- TIFF scripts no longer require `nd2reader` merely to start.
- TIFF pixel size is no longer hard-coded; pass `--pix-micron` instead.
- Area in µm² and centroids are included when applicable.
- Multichannel/stack inputs can be selected with `--channel`, `--z-index`, and `--frame-index`.
- Empty detections and unknown pixel sizes produce warnings instead of silent misleading measurements.

## Batch examples

ND2, up to 8 random files in the current directory:

```bash
bash runDetectRandom8files_condensates.sh
```

TIFF, up to 8 random files in the current directory:

```bash
bash forTifs/runt_DetectRandom8files_condensates.sh
```

The shell scripts quote filenames and avoid parsing `ls` output.

## Google Colab batch processing

```bash
pip install -r requirements.txt
python colab_drive_batch_runner.py \
  --drive-folder-link "https://drive.google.com/drive/folders/<FOLDER_ID>" \
  --repo-root "/content/Condensate-Detection" \
  --mount-drive \
  --clear-output \
  --pix-micron 0.070556640625
```

Add `--watershed` to use watershed segmentation. The Colab runner writes per-image logs under `_figs/logs/` and copies `_figs` to the requested output directory.

## Dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install numpy pandas scipy scikit-image matplotlib imageio nd2reader gdown
```
