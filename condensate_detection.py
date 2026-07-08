#!/usr/bin/env python3
"""Shared condensate-detection pipeline for ND2 and TIFF-like microscopy images."""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import color, exposure, filters, measure, morphology, segmentation
from skimage.feature import peak_local_max
from skimage.util import img_as_float, img_as_ubyte

VALID_THRESHOLDS = {"otsu", "yen", "tri"}
TIFF_EXTENSIONS = {".tif", ".tiff", ".jp2", ".j2k", ".jpf", ".jpx"}


@dataclass(frozen=True)
class DetectionConfig:
    input_path: Path
    output_dir: Path = Path("_figs")
    use_watershed: bool = False
    sigma: float = 2.5
    threshold_method: str = "otsu"
    dilation_radius: int = 5
    watershed_footprint: int = 30
    peak_merge_radius: int = 20
    pix_micron: float | None = None
    channel: int | None = None
    z_index: int | None = None
    frame_index: int = 0
    clear_output: bool = False


@dataclass(frozen=True)
class ImageInput:
    name: str
    image: np.ndarray
    pix_micron: float | None
    source_kind: str


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect condensates in ND2 or TIFF-like microscopy images.")
    parser.add_argument("input", help="Input image (.nd2, .tif, .tiff, .jp2, .j2k, .jpf, .jpx)")
    parser.add_argument("--watershed", action="store_true", help="Split nearby objects with marker watershed")
    parser.add_argument("--output-dir", default="_figs", help="Directory for CSV and diagnostic image outputs")
    parser.add_argument("--clear-output", action="store_true", help="Remove the output directory before this run")
    parser.add_argument("--sigma", type=float, default=2.5, help="Gaussian smoothing sigma")
    parser.add_argument("--threshold", choices=sorted(VALID_THRESHOLDS), default="otsu", help="Edge threshold method")
    parser.add_argument("--dilation-radius", type=int, default=5, help="Binary dilation disk radius")
    parser.add_argument("--watershed-footprint", type=int, default=30, help="Square footprint size for peak detection")
    parser.add_argument("--peak-merge-radius", type=int, default=20, help="Disk radius for merging nearby watershed peaks")
    parser.add_argument("--pix-micron", type=float, default=None, help="Pixel size in microns; overrides metadata/defaults")
    parser.add_argument("--channel", type=int, default=None, help="Channel index for multichannel images")
    parser.add_argument("--z-index", type=int, default=None, help="Z/slice index for stacks")
    parser.add_argument("--frame-index", type=int, default=0, help="Frame index for ND2/time-series data")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> DetectionConfig:
    return DetectionConfig(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        use_watershed=args.watershed,
        sigma=args.sigma,
        threshold_method=args.threshold,
        dilation_radius=args.dilation_radius,
        watershed_footprint=args.watershed_footprint,
        peak_merge_radius=args.peak_merge_radius,
        pix_micron=args.pix_micron,
        channel=args.channel,
        z_index=args.z_index,
        frame_index=args.frame_index,
        clear_output=args.clear_output,
    )


def load_input(path: Path, pix_micron_override: float | None, channel: int | None, z_index: int | None, frame_index: int) -> ImageInput:
    suffix = path.suffix.lower()
    if suffix == ".nd2":
        return load_nd2(path, pix_micron_override, channel, z_index, frame_index)
    if suffix in TIFF_EXTENSIONS:
        return load_tiff_like(path, pix_micron_override, channel, z_index)
    raise ValueError(f"Unsupported input extension '{suffix}'.")


def load_nd2(path: Path, pix_micron_override: float | None, channel: int | None, z_index: int | None, frame_index: int) -> ImageInput:
    from nd2reader import ND2Reader

    with ND2Reader(str(path)) as reader:
        metadata_pix = reader.metadata.get("pixel_microns")
        pix_micron = pix_micron_override if pix_micron_override is not None else metadata_pix
        image = np.asarray(reader[frame_index])
    image = select_2d_plane(image, channel=channel, z_index=z_index)
    return ImageInput(path.stem, image, pix_micron, "nd2")


def load_tiff_like(path: Path, pix_micron_override: float | None, channel: int | None, z_index: int | None) -> ImageInput:
    image = np.asarray(iio.imread(path))
    image = select_2d_plane(image, channel=channel, z_index=z_index)
    return ImageInput(path.stem, image, pix_micron_override, "tiff")


def select_2d_plane(image: np.ndarray, channel: int | None = None, z_index: int | None = None) -> np.ndarray:
    arr = np.squeeze(np.asarray(image))
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[-1] in (3, 4) and channel is None and z_index is None:
        return color.rgb2gray(arr[..., :3])
    if arr.ndim == 3 and arr.shape[-1] in (3, 4) and channel is not None:
        return arr[..., channel]
    if arr.ndim == 3:
        idx = 0 if z_index is None else z_index
        plane = arr[idx]
        if plane.ndim == 3 and plane.shape[-1] in (3, 4):
            return color.rgb2gray(plane[..., :3]) if channel is None else plane[..., channel]
        return np.squeeze(plane)
    if arr.ndim == 4:
        z = 0 if z_index is None else z_index
        ch = 0 if channel is None else channel
        # Common cases: Z/Y/X/C or Z/C/Y/X. Prefer channel-last when present.
        if arr.shape[-1] in (3, 4):
            return arr[z, ..., ch]
        return arr[z, ch, ...]
    raise ValueError(f"Expected a 2D image or selectable stack, got shape {arr.shape}.")


def normalize_for_processing(image: np.ndarray) -> np.ndarray:
    arr = img_as_float(image)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def edge_threshold_mask(image: np.ndarray, sigma: float, threshold_method: str, dilation_radius: int) -> np.ndarray:
    if threshold_method not in VALID_THRESHOLDS:
        raise ValueError(f"Unknown threshold '{threshold_method}'. Choose one of {sorted(VALID_THRESHOLDS)}.")
    smoothed = filters.gaussian(normalize_for_processing(image), sigma=sigma, preserve_range=True)
    edges = filters.sobel(smoothed)
    if threshold_method == "otsu":
        threshold_value = filters.threshold_otsu(edges)
    elif threshold_method == "yen":
        threshold_value = filters.threshold_yen(edges)
    else:
        threshold_value = filters.threshold_triangle(edges)

    mask = edges > threshold_value
    thin = morphology.skeletonize(mask)
    filled = ndi.binary_fill_holes(thin)
    opened = morphology.opening(filled)
    return morphology.dilation(opened, footprint=morphology.disk(dilation_radius))


def label_mask(mask: np.ndarray) -> np.ndarray:
    return measure.label(mask)


def watershed_labels(image: np.ndarray, mask: np.ndarray, sigma: float, footprint_size: int, peak_merge_radius: int) -> np.ndarray:
    if not np.any(mask):
        return np.zeros_like(mask, dtype=np.int32)
    processed = normalize_for_processing(image)
    masked = processed * mask
    smoothed = filters.gaussian(masked, sigma=sigma, preserve_range=True)
    # Use negative intensity as the watershed elevation map so bright condensate centers become basins.
    elevation = -smoothed
    footprint = np.ones((footprint_size, footprint_size), dtype=bool)
    peaks = peak_local_max(smoothed, footprint=footprint, labels=mask)
    if peaks.size == 0:
        return np.zeros_like(mask, dtype=np.int32)
    peak_mask = np.zeros_like(mask, dtype=bool)
    peak_mask[tuple(peaks.T)] = True
    merged_peaks = morphology.dilation(peak_mask, footprint=morphology.disk(peak_merge_radius))
    markers = measure.label(merged_peaks)
    return segmentation.watershed(elevation, markers, watershed_line=True, mask=mask)


def measurement_table(labels: np.ndarray, image: np.ndarray, pix_micron: float | None) -> pd.DataFrame:
    props = measure.regionprops(labels, intensity_image=image)
    rows = []
    for region in props:
        mean_intensity = region.intensity_mean if hasattr(region, "intensity_mean") else region.mean_intensity
        equivalent_diameter = (
            region.equivalent_diameter_area
            if hasattr(region, "equivalent_diameter_area")
            else region.equivalent_diameter
        )
        row = {
            "Label": region.label,
            "Areas (pix^2)": region.area,
            "Mean Intensity": mean_intensity,
            "Equivalent Diameter (pix)": equivalent_diameter,
            "Eccentricity": region.eccentricity,
            "Centroid row (pix)": region.centroid[0],
            "Centroid col (pix)": region.centroid[1],
            "BBox coords (pix)": region.bbox,
        }
        if pix_micron is not None:
            row["Area (micron^2)"] = region.area * pix_micron**2
            row["Equivalent Diameter (micron)"] = equivalent_diameter * pix_micron
        rows.append(row)
    return pd.DataFrame(rows)


def draw_overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    display = normalize_for_processing(image)
    vmin, vmax = np.percentile(display, q=(0.05, 99.95))
    if vmin == vmax:
        vmin, vmax = float(np.min(display)), float(np.max(display) or 1.0)
    equalized = exposure.rescale_intensity(display, in_range=(vmin, vmax), out_range=(0.0, 1.0))
    equalized = exposure.equalize_adapthist(equalized)
    rgb = color.gray2rgb(img_as_ubyte(equalized))
    boundaries = segmentation.find_boundaries(labels, mode="outer")
    rgb[boundaries] = (220, 20, 20)
    return rgb


def save_labeled_overlay(image: np.ndarray, labels: np.ndarray, df: pd.DataFrame, output_path: Path) -> None:
    overlay = draw_overlay(image, labels)
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(10, 10))
    ax.imshow(overlay)
    if not df.empty:
        for _, row in df.iterrows():
            ax.text(row["Centroid col (pix)"], row["Centroid row (pix)"], str(int(row["Label"])), fontsize=15, color="palegoldenrod")
    ax.set_title("Detected condensates (red) on image")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_detection(config: DetectionConfig) -> pd.DataFrame:
    if config.clear_output and config.output_dir.exists():
        shutil.rmtree(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    image_input = load_input(config.input_path, config.pix_micron, config.channel, config.z_index, config.frame_index)
    if image_input.pix_micron is None:
        print("[WARN] Pixel size is unknown; micron-based measurements will be omitted. Use --pix-micron to add them.")
    print(f"Opening file: {config.input_path}")
    mask = edge_threshold_mask(image_input.image, config.sigma, config.threshold_method, config.dilation_radius)
    labels = watershed_labels(image_input.image, mask, config.sigma, config.watershed_footprint, config.peak_merge_radius) if config.use_watershed else label_mask(mask)
    df = measurement_table(labels, image_input.image, image_input.pix_micron)
    if df.empty:
        print("[WARN] No condensates were detected.")
    stem = image_input.name
    df.to_csv(config.output_dir / f"{stem}_data.csv", index=False)
    save_labeled_overlay(image_input.image, labels, df, config.output_dir / f"{stem}_compimg.png")
    save_run_values(config, image_input, config.output_dir / f"{stem}_runvalues.csv")
    return df


def save_run_values(config: DetectionConfig, image_input: ImageInput, output_path: Path) -> None:
    values = {
        "filename": [str(config.input_path)],
        "source kind": [image_input.source_kind],
        "pix to micron": [image_input.pix_micron],
        "watershed": [config.use_watershed],
        "dilation radius": [config.dilation_radius],
        "sigma": [config.sigma],
        "threshold type": [config.threshold_method],
        "watershed footprint": [config.watershed_footprint if config.use_watershed else None],
        "peak merge radius": [config.peak_merge_radius if config.use_watershed else None],
        "channel": [config.channel],
        "z index": [config.z_index],
        "frame index": [config.frame_index],
    }
    pd.DataFrame(values).to_csv(output_path, index=False)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_detection(config_from_args(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
