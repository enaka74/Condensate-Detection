"""Focus scoring in droplet boundary bands; scores never rescale measured intensities.

Scores are heuristic sharpness measures, not a calibrated focal distance.
Only small crops and an N-droplet by N-Z score table are needed in memory.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class FocusRegion:
    droplet_id: int
    slices: tuple
    band: np.ndarray
    interior: np.ndarray
    background: np.ndarray


def focus_regions(circles, labels, px, cfg):
    """Use the fitted boundary, even when the measurement disk was shrunk."""
    regions = []
    d = cfg.focus_downsample
    half_width = cfg.focus_band_um / px
    padding = half_width + 4 * cfg.focus_smooth_um / px + 2*d
    for c in circles:
        if c.excluded:
            continue
        cy, cx, radius = c.center_y_px, c.center_x_px, c.fitted_radius_px
        y0, x0 = max(0, int(np.floor(cy-radius-padding))), max(0, int(np.floor(cx-radius-padding)))
        y1 = min(labels.shape[0], int(np.ceil(cy+radius+padding))+1)
        x1 = min(labels.shape[1], int(np.ceil(cx+radius+padding))+1)
        sl = (slice(y0, y1), slice(x0, x1))
        yy, xx = np.mgrid[y0:y1:d, x0:x1:d]
        distance = np.hypot(yy-cy, xx-cx)
        band = np.abs(distance-radius) <= half_width
        nearby = labels[sl][::d, ::d]
        band &= (nearby == 0) | (nearby == c.droplet_id)
        inside = (distance < radius) & ((nearby == 0) | (nearby == c.droplet_id))
        background = (distance > radius+half_width) & (nearby == 0)
        regions.append(FocusRegion(c.droplet_id, sl, band, inside, background))
    return regions


def score_brightfield(image, regions, px, cfg):
    """Mean squared Sobel gradient / squared mean BF intensity in the band.

Gaussian smoothing suppresses pixel noise before subsampling. Identical spatial
bands and parameters are used for all Z and times. Uniform/invalid crops yield
NaN, so they cannot be mistaken for a confident focus estimate.
"""
    scores = np.full(len(regions), np.nan)
    d = cfg.focus_downsample
    sigma = max(cfg.focus_smooth_um/px, d/2)
    for i, r in enumerate(regions):
        if r.band.sum() < 16:
            continue
        crop = np.asarray(image[r.slices], dtype=np.float32)
        if not np.isfinite(crop).all():
            continue
        smooth = ndi.gaussian_filter(crop, sigma)[::d, ::d]
        level = float(np.mean(smooth[r.band]))
        if level <= 0:
            continue
        gy = ndi.sobel(smooth, axis=0) / (8*d*px)
        gx = ndi.sobel(smooth, axis=1) / (8*d*px)
        score = float(np.mean((gx*gx + gy*gy)[r.band])) / level**2
        if np.isfinite(score) and score > 1e-12:
            scores[i] = score
    return scores


def score_cy5(image, regions, px, cfg):
    """Boundary gradient energy / squared background-subtracted interior mean.

Low-SNR crops are invalid rather than amplified by normalization. All processing
here is for focus decisions only; quantify() still uses original pixel values.
"""
    scores = np.full(len(regions),np.nan)
    d = cfg.focus_downsample
    sigma = max(cfg.focus_smooth_um/px,d/2)
    for i,r in enumerate(regions):
        if min(r.band.sum(),r.interior.sum(),r.background.sum()) < 16:
            continue
        raw = np.asarray(image[r.slices],dtype=np.float32)
        if not np.isfinite(raw).all():
            continue
        smooth = ndi.gaussian_filter(raw,sigma)[::d,::d]
        bg_values = raw[::d,::d][r.background]
        bg = float(np.median(bg_values))
        noise = max(1.,float(1.4826*np.median(np.abs(bg_values-bg))))
        signal = float(np.mean(smooth[r.interior]))-bg
        if signal < cfg.focus_min_snr*noise:
            continue
        gy = ndi.sobel(smooth,axis=0)/(8*d*px)
        gx = ndi.sobel(smooth,axis=1)/(8*d*px)
        value = float(np.mean((gy*gy+gx*gx)[r.band]))/signal**2
        if np.isfinite(value) and value > 1e-12:
            scores[i] = value
    return scores


def choose_focus(zs, scores, previous_z, reference_z, margin):
    """Relative-score hysteresis, deterministic ties, explicit unreliable fallback."""
    zs, scores = np.asarray(zs, int), np.asarray(scores, float)
    if not len(zs) or scores.shape != zs.shape:
        raise ValueError('Focus selection requires one score per available Z')
    valid = np.isfinite(scores) & (scores > 0)
    flags = []
    preferred = reference_z if previous_z is None else previous_z
    fallback = int(min(zs, key=lambda z: (abs(z-preferred), z)))
    if not valid.any():
        selected = fallback
        best_z, best, confidence = fallback, np.nan, np.nan
        flags.append('focus_uninformative')
    else:
        best = float(np.max(scores[valid]))
        maxima = zs[valid & np.isclose(scores, best, rtol=1e-12, atol=0)]
        best_z = int(min(maxima, key=lambda z: (abs(z-preferred), z)))
        near = zs[valid & (scores >= best*(1-margin))]
        if previous_z is not None and previous_z in near:
            selected = int(previous_z)
            if selected != best_z:
                flags.append('focus_hysteresis')
        else:
            selected = best_z
        ordered = np.sort(scores[valid])
        confidence = float((best-ordered[-2])/best) if len(ordered) > 1 else np.nan
        if len(ordered) < 2:
            flags.append('focus_insufficient_candidates')
        elif confidence <= margin:
            flags.append('focus_ambiguous')
        if not valid.all():
            flags.append('focus_invalid_candidates')
    if selected in (int(zs.min()), int(zs.max())):
        flags.append('focus_at_z_limit')
    if previous_z is not None and selected != previous_z:
        flags.append('focus_z_changed')
    return dict(z_index=selected, previous_z_index=previous_z,
                focus_best_z_index=best_z, focus_best_score=best,
                focus_score=float(scores[np.flatnonzero(zs == selected)[0]]),
                focus_confidence=confidence, focus_qc=';'.join(flags))


def select_focus(zs, matrix, ids, previous, reference_z, cfg):
    """Frame mode weights each usable droplet equally after per-droplet normalization."""
    if matrix.shape != (len(ids), len(zs)):
        raise ValueError('Invalid focus score matrix shape')
    if not ids:
        return {}, np.full(len(zs), np.nan)
    if cfg.focus_mode == 'frame':
        valid = np.isfinite(matrix) & (matrix > 0)
        maxima = np.max(np.where(valid, matrix, 0), axis=1)
        usable = maxima > 0
        scope = np.full(len(zs), np.nan)
        if usable.any():
            # Missing/invalid scores contribute zero rather than changing the
            # population of droplets being compared between candidate planes.
            normalized = np.where(valid[usable], matrix[usable], 0)/maxima[usable, None]
            scope = np.median(normalized, axis=0)
            scope[scope <= 0] = np.nan
        prior = previous.get(ids[0])
        choice = choose_focus(zs, scope, prior, reference_z, cfg.focus_switch_margin)
        return {did: dict(choice) for did in ids}, scope
    choices = {did: choose_focus(zs, matrix[i], previous.get(did), reference_z,
                                 cfg.focus_switch_margin) for i, did in enumerate(ids)}
    return choices, np.full(len(zs), np.nan)
