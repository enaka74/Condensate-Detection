"""Plane-streamed ND2 analysis of FAM condensates and Cy5 in water droplets.

Measurements are 2D apparent quantities. IDs are local to (position, z).
No projection, 3D counting, intensity rescaling, or bleaching correction is applied.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import hashlib
from pathlib import Path
import uuid

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from skimage import feature, filters, measure, morphology, segmentation, transform


@dataclass
class Config:
    fam_channel: str = 'auto'
    cy5_channel: str = 'auto'
    bf_channel: str = 'auto'  # 'none' forces FAM boundary detection
    boundary_source: str = 'fam'  # Radius contour: fam / bf / auto
    circle_center_source: str = 'cy5'  # cy5 / boundary (previous method)
    circle_center_method: str = 'smoothed_peak'  # smoothed_peak / contour
    center_peak_smooth_fraction: float = 0.25  # Gaussian sigma / Cy5 equivalent radius
    center_peak_min_smooth_um: float = 1.0
    center_match_min_iou: float = 0.10
    z_indices: list[int] | None = None  # None = every plane, independently
    positions: list[int] | None = None
    max_timepoints: int | None = None
    pixel_size_um: float | None = None
    droplet_min_diameter_um: float = 8.0
    droplet_max_diameter_um: float = 180.0
    droplet_threshold_sigma: float = 3.0
    droplet_boundary_fraction: float = 0.35
    droplet_min_solidity: float = 0.80
    boundary_downsample: int = 4
    edge_exclusion_um: float = 1.5
    background_ring_um: float = 4.0
    spot_smooth_um: float = 0.25
    spot_background_um: float = 2.0
    spot_threshold_sigma: float = 4.0
    spot_min_relative_excess: float = 0.10
    spot_min_area_px: int = 3
    spot_max_diameter_um: float = 8.0
    spot_peak_distance_um: float = 0.6
    dilute_guard_um: float = 0.5
    apparent_size_warning_um: float = 0.8  # heuristic QC, NOT optical calibration
    registration: bool = False  # Legacy option; True is rejected for fixed masks.
    max_shift_um: float = 3.0  # Accepted for old config files; no longer used.
    overlay_every: int = 10
    min_background_pixels: int = 100

    def validate(self):
        positive = ('droplet_min_diameter_um', 'droplet_max_diameter_um',
                    'droplet_threshold_sigma', 'background_ring_um',
                    'spot_smooth_um', 'spot_background_um', 'spot_threshold_sigma',
                    'spot_max_diameter_um', 'spot_peak_distance_um',
                    'center_peak_min_smooth_um')
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        for name in ('edge_exclusion_um', 'dilute_guard_um', 'spot_min_relative_excess'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be nonnegative')
        if self.boundary_downsample < 1 or self.overlay_every < 1 or self.spot_min_area_px < 1:
            raise ValueError('Downsample, overlay interval and minimum area must be >= 1')
        if self.max_timepoints is not None and self.max_timepoints < 1:
            raise ValueError('max_timepoints must be positive')
        if self.pixel_size_um is not None and self.pixel_size_um <= 0:
            raise ValueError('pixel_size_um must be positive')
        if self.boundary_source not in ('auto', 'fam', 'bf'):
            raise ValueError('boundary_source must be auto, fam or bf')
        if self.circle_center_source not in ('cy5', 'boundary'):
            raise ValueError('circle_center_source must be cy5 or boundary')
        if self.circle_center_method not in ('smoothed_peak', 'contour'):
            raise ValueError('circle_center_method must be smoothed_peak or contour')
        if not 0 < self.center_peak_smooth_fraction <= 1:
            raise ValueError('center_peak_smooth_fraction must be in (0, 1]')
        if not np.isfinite(self.center_peak_min_smooth_um):
            raise ValueError('center_peak_min_smooth_um must be finite')
        if not 0 < self.center_match_min_iou <= 1:
            raise ValueError('center_match_min_iou must be in (0, 1]')
        if not 0 < self.droplet_boundary_fraction < 1:
            raise ValueError('droplet_boundary_fraction must be between 0 and 1')
        if self.droplet_min_diameter_um >= self.droplet_max_diameter_um:
            raise ValueError('Droplet minimum diameter must be less than maximum')
        if self.registration:
            raise ValueError('Circular masks are fixed at all times. Set registration=false in older configs.')


def robust_sigma(x):
    x = np.asarray(x)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def resolve_channel(names, choice, kind, optional=False):
    if choice == 'none' and optional:
        return None
    if choice != 'auto':
        if str(choice).isdigit():
            i = int(choice)
            if 0 <= i < len(names):
                return i
        matches = [i for i, n in enumerate(names) if n.casefold() == str(choice).casefold()]
    else:
        aliases = {'fam': ('fam', 'fitc'), 'cy5': ('cy5',),
                   'bf': ('bright', 'brightfield', 'transmitted', 'dia', 'bf')}
        matches = [i for i, n in enumerate(names)
                   if any(a in n.casefold() for a in aliases[kind])]
    if len(matches) == 1:
        return matches[0]
    if optional and choice == 'auto' and not matches:
        return None
    raise ValueError(f'Cannot uniquely resolve {kind}={choice!r} from {names}. Set its exact name or index.')


def frame_map(loop_indices):
    result = {}
    for i, axes in enumerate(loop_indices):
        if set(axes) - {'T', 'P', 'Z'}:
            raise ValueError(f'Unsupported acquisition axes: {axes}')
        key = tuple(int(axes.get(k, 0)) for k in ('P', 'Z', 'T'))
        if key in result:
            raise ValueError(f'Duplicate frame coordinates: {key}')
        result[key] = i
    return result


def small_image(img, factor):
    return ndi.gaussian_filter(img.astype(np.float32), max(0.5, factor / 2))[::factor, ::factor]


def detect_droplets(img, px, cfg, source='fam'):
    """Detect large droplets separately from small FAM puncta; use coarse masks."""
    d = cfg.boundary_downsample
    a = small_image(img, d)
    scale = px * d
    amin = np.pi * (cfg.droplet_min_diameter_um / scale / 2) ** 2
    if source == 'bf':
        # Closed transmitted-light edges. Needs validation on real BF images.
        lo, hi = np.percentile(a, (1, 99))
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
        edges = feature.canny(a, sigma=1.5)
        edges = morphology.closing(edges, footprint=morphology.disk(2))
        mask = ndi.binary_fill_holes(edges)
    else:
        sm = ndi.gaussian_filter(a, 1.5)
        # Large scale illumination baseline, preserving the dilute droplet interior.
        bg = ndi.gaussian_filter(sm, cfg.droplet_max_diameter_um / scale / 2)
        residual = sm - bg
        low = residual[residual <= np.percentile(residual, 60)]
        cutoff = np.median(low) + cfg.droplet_threshold_sigma * max(robust_sigma(low), 1.0)
        mask = residual > cutoff
        mask = morphology.closing(mask, footprint=morphology.disk(2))
        mask = ndi.binary_fill_holes(mask)
    mask = morphology.remove_small_objects(mask, max_size=max(1, int(amin)-1))
    distance = ndi.distance_transform_edt(mask)
    peaks = feature.peak_local_max(distance, min_distance=max(2, int(cfg.droplet_min_diameter_um / scale / 2)),
                                   labels=mask, exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (y, x) in enumerate(peaks, 1):
        markers[y, x] = i
    labels = segmentation.watershed(-distance, markers, mask=mask)
    kept = np.zeros_like(labels, dtype=np.int32)
    k = 0
    for r in measure.regionprops(labels):
        region = labels == r.label
        if source == 'fam':
            # Trim out-of-focus halos using each basin's own fluorescence scale.
            local_cutoff = max(cutoff, cfg.droplet_boundary_fraction * np.percentile(residual[region], 90))
            region &= residual > local_cutoff
            region = ndi.binary_fill_holes(region)
            pieces = measure.label(region)
            regions = measure.regionprops(pieces)
            if not regions:
                continue
            r = max(regions, key=lambda q: q.area)
            region = pieces == r.label
        diameter = r.equivalent_diameter_area * scale
        if not cfg.droplet_min_diameter_um <= diameter <= cfg.droplet_max_diameter_um:
            continue
        if r.solidity < cfg.droplet_min_solidity:
            continue
        k += 1
        kept[region] = k
    return transform.resize(kept, img.shape, order=0, preserve_range=True,
                            anti_aliasing=False).astype(np.int32)


@dataclass
class Circle:
    droplet_id: int
    center_y_px: float
    center_x_px: float
    fitted_radius_px: float
    fit_rmse_px: float = np.nan
    radius_scale: float = 1.0
    overlap_group: int = 0
    excluded: bool = False
    exclusion_reason: str = ''
    unresolved_partner_ids: str = ''
    center_source: str = 'boundary'
    center_source_label: int = 0
    center_match_iou: float = np.nan
    center_fit_rmse_px: float = np.nan
    boundary_center_y_px: float = np.nan
    boundary_center_x_px: float = np.nan
    center_method: str = 'contour'
    cy5_contour_center_y_px: float = np.nan
    cy5_contour_center_x_px: float = np.nan
    center_smooth_sigma_px: float = np.nan
    center_peak_value: float = np.nan
    center_top_area_fraction: float = np.nan
    center_qc: str = ''

    @property
    def radius_px(self):
        return self.fitted_radius_px * self.radius_scale


def fit_circles(labels, max_radius_px, fixed_centers=None):
    """Geometric least squares of the longest detected exterior contour.

    Equal arc-length samples prevent diagonal/pixel staircase weighting bias.
    Contour points on the image edge are not physical droplet boundaries and
    are omitted. With fixed_centers, only radius is fitted (the mean distance
    to the specified center). Missing centers are excluded, never inferred
    from the radius contour. Failed fits are retained in the audit CSV.
    """
    circles = []
    for region in measure.regionprops(labels):
        y0, x0, _, _ = region.bbox
        contours = measure.find_contours(np.pad(region.image, 1).astype(float), .5)
        if not contours:
            circles.append(Circle(int(region.label), *region.centroid, np.nan,
                                  excluded=True, exclusion_reason='circle_fit_failed'))
            continue
        contour = max(contours, key=len) - 1 + (y0, x0)
        # Resample the full contour before dropping any artificial image edge.
        cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(contour, axis=0), axis=1))]
        n = min(2048, max(16, int(np.ceil(cumulative[-1]))))
        lengths = np.linspace(0, cumulative[-1], n, endpoint=False)
        points = np.column_stack([np.interp(lengths, cumulative, contour[:, k]) for k in range(2)])
        physical = ((points[:, 0] > -.49) & (points[:, 0] < labels.shape[0]-.51)
                    & (points[:, 1] > -.49) & (points[:, 1] < labels.shape[1]-.51))
        points = points[physical]
        circle = Circle(int(region.label), *region.centroid, np.nan)
        if fixed_centers is not None and region.label not in fixed_centers:
            circle.center_y_px = circle.center_x_px = np.nan
            circle.excluded, circle.exclusion_reason = True, 'no_unique_cy5_center'
            circles.append(circle)
            continue
        if len(points) < 8 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            circle.excluded, circle.exclusion_reason = True, 'insufficient_circle_boundary'
            circles.append(circle)
            continue
        initial_center = np.array(region.centroid if fixed_centers is None else fixed_centers[region.label])
        initial_radius = np.mean(np.linalg.norm(points - initial_center, axis=1))
        if initial_radius <= .5:
            circle.excluded, circle.exclusion_reason = True, 'insufficient_circle_boundary'
            circles.append(circle)
            continue
        def residual(params):
            return np.linalg.norm(points - params[:2], axis=1) - params[2]
        if fixed_centers is not None:
            circle.center_y_px, circle.center_x_px = map(float, initial_center)
            circle.fitted_radius_px = float(initial_radius)
            circle.fit_rmse_px = float(np.sqrt(np.mean(residual([*initial_center, initial_radius])**2)))
            if not np.all(np.isfinite(initial_center)) or not np.isfinite(initial_radius) or initial_radius > max_radius_px:
                circle.excluded, circle.exclusion_reason = True, 'circle_fit_failed_or_out_of_range'
            circles.append(circle)
            continue
        fit = least_squares(residual, [*initial_center, initial_radius],
                            bounds=([-np.inf, -np.inf, .5], [np.inf, np.inf, np.inf]),
                            max_nfev=300)
        circle.center_y_px, circle.center_x_px, circle.fitted_radius_px = map(float, fit.x)
        circle.fit_rmse_px = float(np.sqrt(np.mean(fit.fun**2)))
        if not fit.success or not np.all(np.isfinite(fit.x)) or circle.fitted_radius_px > max_radius_px:
            circle.excluded, circle.exclusion_reason = True, 'circle_fit_failed_or_out_of_range'
        circles.append(circle)
    return circles


def match_center_regions(boundary_labels, center_labels, min_iou):
    """Mutual unique best IoU matches. No Cy5 region can serve two droplets."""
    nr, nc = int(boundary_labels.max()), int(center_labels.max())
    if nr == 0 or nc == 0:
        return {}
    scores = np.zeros((nr, nc), dtype=float)
    center_area = np.bincount(center_labels.ravel(), minlength=nc+1)[1:]
    for r in measure.regionprops(boundary_labels):
        overlap = np.bincount(center_labels[r.slice][r.image], minlength=nc+1)[1:]
        union = r.area + center_area - overlap
        scores[r.label-1] = np.divide(overlap, union, out=np.zeros(nc), where=union > 0)
    matches = {}
    for i in range(nr):
        j = int(np.argmax(scores[i]))
        score = scores[i, j]
        if score < min_iou or int(np.argmax(scores[:, j])) != i:
            continue
        if np.count_nonzero(np.isclose(scores[i], score, rtol=0, atol=1e-12)) != 1:
            continue
        if np.count_nonzero(np.isclose(scores[:, j], score, rtol=0, atol=1e-12)) != 1:
            continue
        matches[i+1] = (j+1, float(score))
    return matches


@dataclass
class PeakCenter:
    center_y_px: float = np.nan
    center_x_px: float = np.nan
    sigma_px: float = np.nan
    value: float = np.nan
    top_area_fraction: float = np.nan
    qc: str = ''
    failure: str = ''


def cy5_peak_surface(coarse_image, coarse_labels, region, sigma):
    """Local smoothed brightness, with labeled neighbors replaced by oil baseline.

    The target is NOT multiplied by its segmentation mask. Its measured halo
    and the surrounding oil remain, avoiding an artificial target-mask edge.
    Coordinates are on the [::downsample] grid of small_image.
    """
    pad = int(np.ceil(4*sigma)) + 2
    y0, x0, y1, x1 = region.bbox
    y0, x0 = max(0, y0-pad), max(0, x0-pad)
    y1, x1 = min(coarse_image.shape[0], y1+pad), min(coarse_image.shape[1], x1+pad)
    labels = coarse_labels[y0:y1, x0:x1]
    patch = coarse_image[y0:y1, x0:x1].copy()
    oil = patch[(labels == 0) & np.isfinite(patch)]
    baseline = float(np.median(oil)) if oil.size else float(np.nanpercentile(patch, 10))
    patch[(labels != 0) & (labels != region.label)] = baseline
    # Remove isolated camera spikes before smoothing the broad droplet profile.
    patch = ndi.median_filter(patch, size=3, mode='nearest')
    surface = ndi.gaussian_filter(patch, sigma, mode='nearest')
    return surface, labels == region.label, (y0, x0), baseline


def estimate_peak_centers(cy5, labels, px, cfg):
    """Find the summit of each independently detected Cy5 brightness mound.

    A local quadratic peak gives subpixel coordinates when its Hessian is
    negative definite. Exactly tied summits use their pixel centroid and are
    flagged; broad tops (>=25% of ROI within 1% of peak-to-oil contrast) are
    flagged too. No signal or a maximum at the ROI/FOV boundary is excluded.
    This is a brightness maximum, not a guarantee of the geometric center.
    """
    if cy5.shape != labels.shape or cy5.ndim != 2:
        raise ValueError('Cy5 image and center labels must be matching 2D arrays')
    d = cfg.boundary_downsample
    # Float64 retains small curvature in broad, nearly uniform droplets.
    coarse = ndi.gaussian_filter(cy5.astype(np.float64), max(.5, d/2))[::d, ::d]
    coarse_labels = labels[::d, ::d]
    results = {int(i): PeakCenter(failure='cy5_peak_region_too_small')
               for i in np.unique(labels) if i}
    for region in measure.regionprops(coarse_labels):
        sigma = max(cfg.center_peak_min_smooth_um/(px*d),
                    cfg.center_peak_smooth_fraction*np.sqrt(region.area/np.pi))
        result = PeakCenter(sigma_px=float(sigma*d))
        results[int(region.label)] = result
        surface, own, origin, baseline = cy5_peak_surface(coarse, coarse_labels, region, sigma)
        if not np.all(np.isfinite(surface)):
            result.failure = 'cy5_peak_nonfinite'
            continue
        peak = float(np.max(surface[own]))
        contrast = peak - baseline
        if contrast <= max(abs(peak), abs(baseline), 1.)*1e-9:
            result.failure = 'cy5_peak_no_signal'
            continue
        result.value = peak
        result.top_area_fraction = float(np.mean(surface[own] >= peak-.01*contrast))
        flags = []
        if result.top_area_fraction >= .25:
            flags.append('broad_peak')
        top = np.argwhere(own & (surface >= peak-contrast*1e-10))
        point = top.mean(axis=0)
        if len(top) > 1:
            flags.append('tied_peak')
            plateau = own & (surface >= peak-contrast*1e-10)
            iy, ix = np.rint(point).astype(int)
            if ndi.label(plateau)[1] != 1 or not plateau[iy, ix]:
                result.failure, result.qc = 'cy5_peak_ambiguous', ';'.join(flags)
                continue
        else:
            y, x = top[0]
            if 0 < y < surface.shape[0]-1 and 0 < x < surface.shape[1]-1:
                sy, sx = np.mgrid[-1:2, -1:2]
                design = np.column_stack([np.ones(9), sy.ravel(), sx.ravel(),
                                          .5*sy.ravel()**2, (sy*sx).ravel(), .5*sx.ravel()**2])
                fit = np.linalg.lstsq(design, surface[y-1:y+2, x-1:x+2].ravel(), rcond=None)[0]
                hessian = np.array([[fit[3], fit[4]], [fit[4], fit[5]]])
                if np.all(np.linalg.eigvalsh(hessian) < -contrast*1e-12):
                    delta = -np.linalg.solve(hessian, fit[1:3])
                    if np.all(np.abs(delta) <= 1):
                        point += delta
                    else:
                        flags.append('integer_peak')
                else:
                    flags.append('integer_peak')
        iy, ix = np.rint(point).astype(int)
        # Interior maximum must be surrounded by this droplet in the sampling
        # grid. Reject truncated maxima; do not fall back to the contour center.
        interior = ndi.binary_erosion(own, structure=np.ones((3, 3)), border_value=0)
        if not interior[iy, ix] or not np.all(interior[top[:, 0], top[:, 1]]):
            result.failure = 'cy5_peak_on_boundary'
        else:
            result.center_y_px, result.center_x_px = map(float, (point+origin)*d)
        result.qc = ';'.join(flags)
    return results


def fit_channel_circles(boundary_labels, cy5_labels, max_radius_px, min_iou,
                        *, cy5_image=None, px=1., cfg=None):
    """Independent Cy5 centers + fixed-center radius from FAM/BF contour."""
    cfg = cfg or Config()
    center_fits = {c.droplet_id: c for c in fit_circles(cy5_labels, max_radius_px)}
    if cfg.circle_center_method == 'smoothed_peak':
        if cy5_image is None:
            raise ValueError('cy5_image is required for smoothed_peak centers')
        peaks = estimate_peak_centers(cy5_image, cy5_labels, px, cfg)
        centers = {i: (p.center_y_px, p.center_x_px) for i, p in peaks.items() if not p.failure}
    else:
        centers = {i: (c.center_y_px, c.center_x_px) for i, c in center_fits.items() if not c.excluded}
    matches = match_center_regions(boundary_labels, cy5_labels, min_iou)
    fixed_centers = {i: centers[j] for i, (j, _) in matches.items() if j in centers}
    previous = {c.droplet_id: c for c in fit_circles(boundary_labels, max_radius_px)}
    circles = fit_circles(boundary_labels, max_radius_px, fixed_centers)
    for c in circles:
        c.center_source = 'cy5'
        c.center_method = cfg.circle_center_method
        old = previous[c.droplet_id]
        if not old.excluded:
            c.boundary_center_y_px, c.boundary_center_x_px = old.center_y_px, old.center_x_px
        if c.droplet_id in matches:
            j, score = matches[c.droplet_id]
            c.center_source_label, c.center_match_iou = j, score
            if not center_fits[j].excluded:
                c.cy5_contour_center_y_px = center_fits[j].center_y_px
                c.cy5_contour_center_x_px = center_fits[j].center_x_px
            if cfg.circle_center_method == 'smoothed_peak':
                p = peaks[j]
                c.center_smooth_sigma_px, c.center_peak_value = p.sigma_px, p.value
                c.center_top_area_fraction, c.center_qc = p.top_area_fraction, p.qc
                if p.failure:
                    c.excluded, c.exclusion_reason = True, p.failure
            elif center_fits[j].excluded:
                c.excluded, c.exclusion_reason = True, 'cy5_center_fit_failed'
            else:
                c.center_fit_rmse_px = center_fits[j].fit_rmse_px
    return circles


def resolve_circle_overlaps(circles):
    """Largest common scale per overlap component, with a 0.90 radius floor.

    An impossible pair excludes BOTH members first. Recompute components on
    survivors; a neighbor is not excluded merely for sharing that component.
    Exact tangency is allowed. All decisions use original fitted circles.
    """
    valid = [c for c in circles if not c.excluded]
    if any(not np.all(np.isfinite([c.center_y_px, c.center_x_px, c.fitted_radius_px]))
           or c.fitted_radius_px <= 0 for c in valid):
        raise ValueError('Circle centers and radii must be finite, with positive radii')
    if len({c.droplet_id for c in circles}) != len(circles):
        raise ValueError('Circle IDs must be unique')
    pairs, impossible = [], {}
    for i, a in enumerate(valid):
        for b in valid[i+1:]:
            distance = np.hypot(a.center_y_px-b.center_y_px, a.center_x_px-b.center_x_px)
            scale = float(distance/(a.fitted_radius_px+b.fitted_radius_px))
            if scale < 1.0:
                pairs.append((a, b, scale))
                if scale < .9 and not np.isclose(scale, .9, rtol=0, atol=1e-12):
                    impossible.setdefault(a.droplet_id, []).append(b.droplet_id)
                    impossible.setdefault(b.droplet_id, []).append(a.droplet_id)
    for c in valid:
        c.radius_scale, c.overlap_group = 1.0, 0
        if c.droplet_id in impossible:
            c.excluded, c.exclusion_reason = True, 'overlap_exceeds_10pct'
            c.unresolved_partner_ids = ';'.join(map(str, sorted(impossible[c.droplet_id])))
            c.radius_scale = np.nan  # rejected: no final measurement radius
    survivors = {c.droplet_id: c for c in valid if not c.excluded}
    adjacency = {i: set() for i in survivors}
    pairs = [(a, b, s) for a, b, s in pairs if not a.excluded and not b.excluded]
    for a, b, _ in pairs:
        adjacency[a.droplet_id].add(b.droplet_id)
        adjacency[b.droplet_id].add(a.droplet_id)
    visited = set()
    for root in sorted(survivors):
        if root in visited:
            continue
        component, pending = set(), [root]
        while pending:
            i = pending.pop()
            if i in component:
                continue
            component.add(i)
            pending.extend(adjacency[i] - component)
        visited |= component
        scale = max(.9, min([1.] + [s for a, b, s in pairs if a.droplet_id in component]))
        for i in component:
            survivors[i].radius_scale = scale
            survivors[i].overlap_group = min(component)
    return circles


def rasterize_circles(circles, shape):
    """Pixel centers strictly inside analytic disks; tangent pixels are excluded."""
    labels = np.zeros(shape, dtype=np.int32)
    for c in circles:
        if c.excluded:
            continue
        cy, cx, r = c.center_y_px, c.center_x_px, c.radius_px
        y0, x0 = max(0, int(np.floor(cy-r))), max(0, int(np.floor(cx-r)))
        y1, x1 = min(shape[0], int(np.ceil(cy+r))+1), min(shape[1], int(np.ceil(cx+r))+1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (yy-cy)**2 + (xx-cx)**2 < r*r*(1-1e-12)
        target = labels[y0:y1, x0:x1]
        if np.any(target[disk]):
            raise RuntimeError('Circle overlap remains; refusing to overwrite masks')
        target[disk] = c.droplet_id
    return labels


def detect_spots(fam, interior, px, cfg):
    # Mask-normalized convolution avoids false puncta from the water/oil step.
    weights = interior.astype(np.float32)
    values = fam.astype(np.float32) * weights
    def smooth(sigma):
        return ndi.gaussian_filter(values, sigma) / np.maximum(ndi.gaussian_filter(weights, sigma), 1e-6)
    sm = smooth(cfg.spot_smooth_um / px)
    bg = smooth(cfg.spot_background_um / px)
    hp = sm - bg
    vals = hp[interior]
    if vals.size < 10:
        return np.zeros(fam.shape, np.int32), np.nan
    # Robust within-droplet high-pass threshold, plus relative excess threshold.
    sigma = max(robust_sigma(vals), 1.0)
    dilute_est = float(np.median(fam[interior]))
    threshold = max(cfg.spot_threshold_sigma * sigma,
                    cfg.spot_min_relative_excess * max(dilute_est, 0))
    mask = interior & (hp > np.median(vals) + threshold)
    mask = morphology.remove_small_objects(mask, max_size=cfg.spot_min_area_px - 1)
    peaks = feature.peak_local_max(hp, labels=mask, exclude_border=False,
                                  min_distance=max(1, round(cfg.spot_peak_distance_um / px)))
    markers = np.zeros(mask.shape, np.int32)
    for i, (y, x) in enumerate(peaks, 1):
        markers[y, x] = i
    labels = segmentation.watershed(-hp, markers, mask=mask)
    out = np.zeros_like(labels)
    n = 0
    for r in measure.regionprops(labels):
        if r.area >= cfg.spot_min_area_px and r.equivalent_diameter_area * px <= cfg.spot_max_diameter_um:
            n += 1
            out[labels == r.label] = n
    return out, threshold


def mean_or_nan(a):
    return float(np.mean(a)) if a.size else np.nan


def ratio(a, b):
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan


def localization_metrics(fam, interior, dense, background):
    """Fractions of positive background-subtracted signal in the same interior.

    Fractional weighting at the top-5% cutoff makes a uniform image exactly
    0.05 even for small ROIs. Missing background/zero signal yields NaN.
    """
    if not np.isfinite(background) or interior.sum() < 10:
        return np.nan, np.nan
    values = np.maximum(fam[interior].astype(np.float64)-background, 0)
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        return np.nan, np.nan
    dense_fraction = values[dense[interior]].sum()/total
    ordered = np.sort(values)[::-1]
    n = .05*len(ordered)
    k = int(n)
    top = ordered[:k].sum() + (n-k)*ordered[k]
    return float(dense_fraction), float(top/total)


def quantify(fam, cy5, labels, px, cfg, saturation=65535, background_exclusion=None):
    rows, spots = [], []
    spot_image = np.zeros(labels.shape, dtype=np.int32)
    ring_px = max(1, int(np.ceil(cfg.background_ring_um / px)))
    for r in measure.regionprops(labels):
        y0, x0, y1, x1 = r.bbox
        pad = ring_px + 2
        y0, x0 = max(0, y0-pad), max(0, x0-pad)
        y1, x1 = min(labels.shape[0], y1+pad), min(labels.shape[1], x1+pad)
        sl = np.s_[y0:y1, x0:x1]
        roi = labels[sl] == r.label
        f, c = fam[sl].astype(np.float32), cy5[sl].astype(np.float32)
        interior = ndi.distance_transform_edt(np.pad(roi, 1))[1:-1, 1:-1] > cfg.edge_exclusion_um / px
        ring = (ndi.distance_transform_edt(~roi) <= ring_px) & (labels[sl] == 0)
        if background_exclusion is not None:
            ring &= ~background_exclusion[sl]
        flags = []
        if r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == labels.shape[0] or r.bbox[3] == labels.shape[1]:
            flags.append('edge_droplet')
        if ring.sum() < cfg.min_background_pixels:
            flags.append('insufficient_background')
            fbg = cbg = np.nan
        else:
            fbg, cbg = float(np.median(f[ring])), float(np.median(c[ring]))
        spot_labels, threshold = detect_spots(f - (fbg if np.isfinite(fbg) else 0), interior, px, cfg)
        dense = spot_labels > 0
        guard = ndi.distance_transform_edt(~dense) <= cfg.dilute_guard_um / px if dense.any() else dense
        dilute = interior & ~guard & ~dense
        if interior.sum() < 10:
            flags.append('insufficient_interior')
        if dilute.sum() < 10:
            flags.append('insufficient_dilute')
        fdil = mean_or_nan(f[dilute]) if dilute.sum() >= 10 else np.nan
        cdil = mean_or_nan(c[dilute]) if dilute.sum() >= 10 else np.nan
        fdense, cdense = mean_or_nan(f[dense]), mean_or_nan(c[dense])
        if not np.isfinite(fdil - fbg) or fdil - fbg <= 0:
            flags.append('invalid_fam_ratio')
        sat_f = float(np.mean(f[roi] >= saturation))
        sat_c = float(np.mean(c[roi] >= saturation))
        if sat_f or sat_c:
            flags.append('saturated')
        p50, p99 = np.percentile(f[interior], (50, 99)) if interior.any() else (np.nan, np.nan)
        dense_fraction, top_fraction = localization_metrics(f, interior, dense, fbg)
        if not np.isfinite(top_fraction):
            flags.append('invalid_localization')
        areas = np.bincount(spot_labels.ravel())[1:].astype(float)*px**2
        diameters = 2*np.sqrt(areas/np.pi)
        q25, median, q75 = np.percentile(diameters, (25, 50, 75)) if diameters.size else (np.nan,)*3
        row = dict(droplet_id=int(r.label), centroid_y_px=r.centroid[0], centroid_x_px=r.centroid[1],
                   droplet_area_um2=r.area*px**2, droplet_diameter_um=r.equivalent_diameter_area*px,
                   interior_area_um2=int(interior.sum())*px**2, condensate_count_2d=int(spot_labels.max()),
                   condensate_area_fraction=ratio(dense.sum(), interior.sum()),
                   fam_condensate_signal_fraction=dense_fraction,
                   fam_top5_signal_fraction=top_fraction,
                   condensate_diameter_q25_um=float(q25), condensate_diameter_median_um=float(median),
                   condensate_diameter_q75_um=float(q75),
                   fam_background=fbg, cy5_background=cbg, fam_dilute_mean=fdil, fam_dense_mean=fdense,
                   fam_dense_minus_dilute=fdense-fdil,
                   fam_dense_dilute_ratio_bgcorrected=ratio(fdense-fbg, fdil-fbg),
                   fam_p99_p50_ratio_bgcorrected=ratio(p99-fbg, p50-fbg),
                   cy5_whole_mean=mean_or_nan(c[roi]), cy5_whole_sum=float(c[roi].sum(dtype=np.float64)),
                   cy5_whole_mean_bgcorrected=mean_or_nan(c[roi])-cbg,
                   cy5_whole_sum_bgcorrected=float(c[roi].sum(dtype=np.float64))-cbg*int(roi.sum()),
                   cy5_interior_mean=mean_or_nan(c[interior]), cy5_dense_mean=cdense, cy5_dilute_mean=cdil,
                   fam_saturated_fraction=sat_f, cy5_saturated_fraction=sat_c,
                   detection_threshold=threshold, qc=';'.join(flags))
        rows.append(row)
        for s in measure.regionprops(spot_labels):
            m = spot_labels == s.label
            sf = mean_or_nan(f[m])
            diameter = s.equivalent_diameter_area * px
            spots.append(dict(droplet_id=int(r.label), condensate_id=int(s.label),
                              centroid_y_px=s.centroid[0]+y0, centroid_x_px=s.centroid[1]+x0,
                              apparent_area_um2=s.area*px**2, apparent_diameter_um=diameter,
                              fam_mean=sf, cy5_mean=mean_or_nan(c[m]),
                              fam_dilute_mean=fdil, fam_excess=sf-fdil,
                              fam_dense_dilute_ratio_bgcorrected=ratio(sf-fbg, fdil-fbg),
                              qc='small_apparent_size' if diameter < cfg.apparent_size_warning_um else ''))
        spot_image[sl][dense] = spot_labels[dense]  # ID is local to each parent ROI
    return rows, spots, spot_image


class CSVWriter:
    def __init__(self, path, fields):
        self.file = open(path, 'w', newline='')
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        self.writer.writeheader()
        self.file.flush()

    def write(self, rows):
        self.writer.writerows(rows)
        self.file.flush()

    def close(self):
        self.file.close()


def save_overlay(fam, cy5, labels, spots, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import gc
    # Bound plotting memory independently of camera resolution. Measurements
    # and saved masks remain full resolution; max pooling preserves small spots.
    d = max(1, int(np.ceil(max(fam.shape)/1200)))
    droplet_edges = ndi.maximum_filter(segmentation.find_boundaries(labels), size=d)[::d, ::d]
    spot_edges = ndi.maximum_filter(segmentation.find_boundaries(spots), size=d)[::d, ::d]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, img, name in zip(axes, (fam, cy5), ('FAM', 'Cy5')):
        lo, hi = np.percentile(img, (1, 99.8))
        ax.imshow(img[::d, ::d], cmap='gray', vmin=lo, vmax=hi)
        if labels.any():
            ax.contour(droplet_edges, levels=[0.5], colors=['cyan'], linewidths=0.5)
        if name == 'FAM' and spots.any():
            ax.contour(spot_edges, levels=[0.5], colors=['red'], linewidths=0.5)
        for r in measure.regionprops(labels):
            ax.text(r.centroid[1]/d, r.centroid[0]/d, str(r.label), color='yellow', fontsize=6)
        ax.set_title(name)
        ax.axis('off')
    fig.suptitle(title + '\nCyan: droplet ROI; red: FAM puncta; display contrast only')
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    del fig, axes
    gc.collect()


def read_plane(f, index):
    a = f.read_frame(index)
    n = len(f.metadata.channels)
    expected = (n, f.sizes['Y'], f.sizes['X'])
    if n == 1 and a.shape == expected[1:]:
        a = a[None]
    if a.shape != expected:
        raise ValueError(f'Unsupported frame shape {a.shape}; expected CYX={expected}')
    return a


def save_circle_qc(img, detected, circles, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle as CirclePatch
    import gc
    d = max(1, int(np.ceil(max(img.shape)/1200)))
    fig, ax = plt.subplots(figsize=(9, 9))
    lo, hi = np.percentile(img, (1, 99.8))
    ax.imshow(img[::d, ::d], cmap='gray', vmin=lo, vmax=hi)
    edges = ndi.maximum_filter(segmentation.find_boundaries(detected), size=d)[::d, ::d]
    if edges.any():
        ax.contour(edges, levels=[.5], colors=['cyan'], linewidths=.3)
    for c in circles:
        if not np.all(np.isfinite([c.fitted_radius_px, c.center_x_px, c.center_y_px])):
            continue
        center = (c.center_x_px/d, c.center_y_px/d)
        ax.add_patch(CirclePatch(center, c.fitted_radius_px/d, fill=False,
                                color='red' if c.excluded else 'yellow', linestyle='--', lw=.7))
        if not c.excluded:
            ax.add_patch(CirclePatch(center, c.radius_px/d, fill=False, color='lime', lw=.8))
        ax.text(*center, str(c.droplet_id), color='red' if c.excluded else 'lime', fontsize=6, clip_on=True)
    ax.set_title('Cyan: radius contour; yellow dashed: fitted circle\nGreen: fixed mask; red dashed: excluded (see circles.csv for unmatched centers)')
    ax.set_xlim(0, img.shape[1]/d)
    ax.set_ylim(img.shape[0]/d, 0)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    del fig, ax
    gc.collect()


def save_center_qc(cy5, circles, path):
    """Show actual Cy5 brightness and both center methods, before shrinking."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle as CirclePatch
    d = max(1, int(np.ceil(max(cy5.shape)/1200)))
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(cy5[::d, ::d], cmap='gray', vmin=np.percentile(cy5, 1), vmax=np.percentile(cy5, 99.8))
    for c in circles:
        if np.isfinite(c.cy5_contour_center_x_px):
            ax.plot(c.cy5_contour_center_x_px/d, c.cy5_contour_center_y_px/d, '+', color='magenta', ms=5)
        if not np.all(np.isfinite([c.center_x_px, c.center_y_px, c.fitted_radius_px])):
            continue
        x, y = c.center_x_px/d, c.center_y_px/d
        color = 'red' if c.excluded else ('orange' if c.center_qc else 'lime')
        ax.plot(x, y, '+', color=color, ms=6)
        ax.add_patch(CirclePatch((x, y), c.fitted_radius_px/d, fill=False, color=color, lw=.5))
        ax.text(x, y, str(c.droplet_id), color=color, fontsize=6, clip_on=True)
    ax.set(xlim=(0, cy5.shape[1]/d), ylim=(cy5.shape[0]/d, 0),
           title='Cy5: magenta = contour center; green = selected center\nOrange = center QC; red = excluded; circles BEFORE shrinking')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inspect_nd2(path):
    import nd2
    with nd2.ND2File(path) as f:
        return dict(sizes=dict(f.sizes), channels=[c.channel.name for c in f.metadata.channels],
                    voxel_um=dict(zip(('x', 'y', 'z'), f.voxel_size())), dtype=str(f.dtype),
                    frames=f.attributes.sequenceCount)


def run(path, output_root, cfg=None):
    """Stream one CYX acquisition frame at a time; output into a unique directory."""
    import nd2
    cfg = cfg or Config()
    cfg.validate()
    path, output_root = Path(path), Path(output_root)
    out = output_root / (path.stem.replace(' ', '_') + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'overlays').mkdir()
    (out / 'masks').mkdir()
    (out / 'circle_qc').mkdir()
    (out / 'center_qc').mkdir()
    metadata = inspect_nd2(path)
    manifest = dict(input_name=path.name, input_size_bytes=path.stat().st_size, config=asdict(cfg),
                    analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    metadata=metadata, status='running', measurement_mode='independent_2d_planes',
                    mask_mode='fixed_fitted_circles', overlap_max_radius_shrink=0.10,
                    versions={p: importlib.metadata.version(p) for p in ('nd2', 'numpy', 'scipy', 'scikit-image')})
    manifest_path = out / 'run.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    writers = []
    try:
        with nd2.ND2File(path) as f:
            names = metadata['channels']
            fam_i = resolve_channel(names, cfg.fam_channel, 'fam')
            cy5_i = resolve_channel(names, cfg.cy5_channel, 'cy5')
            bf_i = resolve_channel(names, cfg.bf_channel, 'bf', optional=True)
            if fam_i == cy5_i or bf_i in (fam_i, cy5_i):
                raise ValueError('FAM, Cy5 and BF must be distinct channels')
            source = ('bf' if bf_i is not None else 'fam') if cfg.boundary_source == 'auto' else cfg.boundary_source
            if source == 'bf' and bf_i is None:
                raise ValueError('BF requested but no BF channel found')
            boundary_i = bf_i if source == 'bf' else fam_i
            px = cfg.pixel_size_um or metadata['voxel_um']['x']
            if not np.isfinite(px) or px <= 0:
                raise ValueError('Missing spatial calibration; set pixel_size_um')
            if cfg.pixel_size_um is None and not np.isclose(px, metadata['voxel_um']['y']):
                raise ValueError('Anisotropic XY pixels are not supported')
            mapping = frame_map(f.loop_indices)
            available_p = sorted({p for p, z, t in mapping})
            available_z = sorted({z for p, z, t in mapping})
            ps = available_p if cfg.positions is None else cfg.positions
            zs = available_z if cfg.z_indices is None else cfg.z_indices
            if not ps or not zs or set(ps)-set(available_p) or set(zs)-set(available_z):
                raise ValueError('Requested position/Z indices do not exist')
            manifest.update(channels=dict(fam=fam_i, cy5=cy5_i, bf=bf_i), boundary_source=source,
                            circle_center_source=cfg.circle_center_source,
                            circle_center_method=cfg.circle_center_method if cfg.circle_center_source == 'cy5' else 'contour',
                            pixel_size_um=px, positions=ps, z_indices=zs,
                            time_note='Per-channel ND2 metadata times; equal timestamps may not resolve sequential channel delays.')
            manifest_path.write_text(json.dumps(manifest, indent=2))
            # Derive measurement schema without keeping any image sequence in memory.
            dummy = np.ones((20, 20), np.uint16)
            dr, ds, _ = quantify(dummy, dummy, dummy.astype(np.int32), px, cfg)
            spot_fields = ['droplet_id', 'condensate_id', 'centroid_y_px', 'centroid_x_px',
                           'apparent_area_um2', 'apparent_diameter_um', 'fam_mean', 'cy5_mean',
                           'fam_dilute_mean', 'fam_excess', 'fam_dense_dilute_ratio_bgcorrected', 'qc']
            context_fields = ['position', 'z_index', 'time_index', 'frame_index', 'fam_time_s', 'cy5_time_s', 'bf_time_s',
                              'channel_delta_s', 'stage_z_um', 'shift_y_px', 'shift_x_px', 'frame_qc']
            geometry_fields = ['circle_center_y_px', 'circle_center_x_px', 'circle_fitted_radius_um',
                               'circle_radius_um', 'circle_radius_scale', 'circle_center_qc']
            droplets = CSVWriter(out/'droplets.csv', context_fields + list(dr[0]) + geometry_fields)
            objects = CSVWriter(out/'condensates.csv', context_fields + spot_fields)
            frames = CSVWriter(out/'frames.csv', context_fields + ['droplet_count', 'status'])
            circle_fields = ['position', 'z_index', 'reference_time_index'] + list(asdict(Circle(1, 0, 0, 1))) + ['final_radius_px', 'final_radius_um']
            circle_audit = CSVWriter(out/'circles.csv', circle_fields)
            writers.extend([droplets, objects, frames, circle_audit])
            bits = f.attributes.bitsPerComponentSignificant
            saturation = (2**bits-1) if np.issubdtype(f.dtype, np.integer) else np.inf
            for p in ps:
                for z in zs:
                    ts = sorted(t for pp, zz, t in mapping if pp == p and zz == z)
                    if cfg.max_timepoints:
                        ts = ts[:cfg.max_timepoints]
                    if not ts:
                        continue
                    labels = None
                    for ti, t in enumerate(ts):
                        fi = mapping[p, z, t]
                        frame = read_plane(f, fi)
                        fam, cy5, boundary = frame[fam_i], frame[cy5_i], frame[boundary_i]
                        md = f.frame_metadata(fi).channels
                        tf = float(md[fam_i].time.relativeTimeMs)/1000
                        tc = float(md[cy5_i].time.relativeTimeMs)/1000
                        if ti == 0:
                            detected = detect_droplets(boundary, px, cfg, source)
                            if cfg.circle_center_source == 'cy5':
                                # Full-field independent segmentation, not an intensity
                                # centroid clipped to the potentially biased FAM ROI.
                                center_labels = detect_droplets(cy5, px, cfg, 'fam')
                                circles = fit_channel_circles(detected, center_labels,
                                            cfg.droplet_max_diameter_um/px/2, cfg.center_match_min_iou,
                                            cy5_image=cy5, px=px, cfg=cfg)
                            else:
                                center_labels = detected
                                circles = fit_circles(detected, cfg.droplet_max_diameter_um/px/2)
                            circles = resolve_circle_overlaps(circles)
                            labels = rasterize_circles(circles, detected.shape)
                            # Excluded droplets and the water annulus removed by shrinking
                            # must not contaminate the external oil-background estimate.
                            background_exclusion = (detected > 0) | (center_labels > 0)
                            geometry = {c.droplet_id: dict(circle_center_y_px=c.center_y_px,
                                        circle_center_x_px=c.center_x_px, circle_fitted_radius_um=c.fitted_radius_px*px,
                                        circle_radius_um=c.radius_px*px, circle_radius_scale=c.radius_scale,
                                        circle_center_qc=c.center_qc)
                                        for c in circles if not c.excluded}
                            circle_audit.write([dict(position=p, z_index=z, reference_time_index=t,
                                               **asdict(c), final_radius_px=c.radius_px if not c.excluded else np.nan,
                                               final_radius_um=c.radius_px*px if not c.excluded else np.nan) for c in circles])
                            np.savez_compressed(out/'masks'/f'p{p:03d}_z{z:03d}_reference.npz',
                                                labels=labels, detected_labels=detected, center_labels=center_labels)
                            save_circle_qc(boundary, detected, circles, out/'circle_qc'/f'p{p:03d}_z{z:03d}.png')
                            save_center_qc(cy5, circles, out/'center_qc'/f'p{p:03d}_z{z:03d}.png')
                            del detected, center_labels
                        current, shift, flag = labels, (0., 0.), 'fixed_circle_mask'
                        context = dict(position=p, z_index=z, time_index=t, frame_index=fi,
                                       fam_time_s=tf, cy5_time_s=tc, channel_delta_s=tc-tf,
                                       bf_time_s=float(md[bf_i].time.relativeTimeMs)/1000 if bf_i is not None else np.nan,
                                       stage_z_um=md[fam_i].position.stagePositionUm.z,
                                       shift_y_px=shift[0], shift_x_px=shift[1], frame_qc=flag)
                        rows, spot_rows, spot_img = quantify(fam, cy5, current, px, cfg, saturation, background_exclusion)
                        droplets.write([{**context, **r, **geometry[r['droplet_id']]} for r in rows])
                        objects.write([{**context, **r} for r in spot_rows])
                        frames.write([{**context, 'droplet_count': len(rows),
                                       'status': 'ok' if rows else 'no_droplets'}])
                        if ti % cfg.overlay_every == 0:
                            save_overlay(fam, cy5, current, spot_img,
                                         out/'overlays'/f'p{p:03d}_z{z:03d}_t{t:05d}.png', f'P={p}, Z={z}, T={t}')
                            np.savez_compressed(out/'masks'/f'p{p:03d}_z{z:03d}_t{t:05d}_spots.npz',
                                                droplet_labels=current, condensate_labels=spot_img)
                        print(f'P{p} Z{z} T{t}: {len(rows)} droplets, {len(spot_rows)} candidate condensates', flush=True)
                        del frame, fam, cy5, boundary, current, spot_img
            manifest['status'] = 'complete'
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        raise
    finally:
        for w in writers:
            w.close()
        manifest_path.write_text(json.dumps(manifest, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('droplet_results'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(inspect_nd2(args.input), indent=2))
        return
    cfg = Config(**json.loads(args.config.read_text())) if args.config else Config()
    print(run(args.input, args.output, cfg))


if __name__ == '__main__':
    main()
