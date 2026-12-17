import csv
import json
from types import SimpleNamespace as NS

import numpy as np
from scipy import ndimage as ndi
import pytest

from droplet_analysis import (Config, detect_droplets, frame_map, quantify,
                              read_plane, resolve_channel, run, Circle, fit_circles,
                              resolve_circle_overlaps, rasterize_circles)


def scene():
    yy, xx = np.mgrid[:160, :160]
    roi = (yy-80)**2 + (xx-80)**2 < 48**2
    fam = np.full(roi.shape, 100., np.float32)
    cy5 = np.full(roi.shape, 30., np.float32)
    fam[roi] = 500
    cy5[roi] = 900
    for x in (65, 95):
        fam += 1000*np.exp(-((yy-80)**2+(xx-x)**2)/8)
    return fam, cy5, roi.astype(np.int32)


def test_count_contrast_and_raw_cy5():
    f, c, labels = scene()
    cfg = Config(edge_exclusion_um=2)
    rows, spots, _ = quantify(f, c, labels, 0.5, cfg)
    assert rows[0]['condensate_count_2d'] == 2
    assert len(spots) == 2
    assert rows[0]['cy5_whole_mean'] == 900
    assert rows[0]['cy5_whole_mean_bgcorrected'] == 870
    assert rows[0]['fam_dense_dilute_ratio_bgcorrected'] > 2
    assert rows[0]['condensate_area_fraction'] < .1
    assert rows[0]['droplet_area_um2'] == np.sum(labels)*.25


def test_uniform_droplet_is_zero_count_and_undefined_dense_contrast():
    f, c, labels = scene()
    f[labels > 0] = 500
    rows, spots, _ = quantify(f, c, labels, .5, Config(edge_exclusion_um=5))
    assert rows[0]['condensate_count_2d'] == 0
    assert spots == []
    assert np.isnan(rows[0]['fam_dense_dilute_ratio_bgcorrected'])
    assert rows[0]['fam_p99_p50_ratio_bgcorrected'] == 1


def test_boundary_ring_does_not_count_as_condensates():
    f, c, labels = scene()
    f[labels > 0] = 500
    rim = (labels > 0) & (ndi.distance_transform_edt(labels) < 3)
    f[rim] = 5000
    rows, _, _ = quantify(f, c, labels, .5, Config(edge_exclusion_um=4))
    assert rows[0]['condensate_count_2d'] == 0


def test_no_dilute_pixels_and_no_background_are_flagged():
    a = np.full((10, 10), 500, np.uint16)
    rows, _, _ = quantify(a, a, np.ones_like(a), .5, Config(edge_exclusion_um=20))
    assert 'insufficient_interior' in rows[0]['qc']
    assert 'insufficient_background' in rows[0]['qc']
    assert np.isnan(rows[0]['fam_dense_dilute_ratio_bgcorrected'])


def test_saturation():
    f, c, labels = scene()
    c[80, 80] = 4095
    rows, _, _ = quantify(f, c, labels, .5, Config(), saturation=4095)
    assert 'saturated' in rows[0]['qc']


def test_fam_and_bf_droplet_detection():
    f, _, _ = scene()
    cfg = Config(boundary_downsample=2, droplet_min_diameter_um=15, droplet_max_diameter_um=80)
    assert detect_droplets(f, .5, cfg).max() == 1
    yy, xx = np.mgrid[:160, :160]
    radius = np.sqrt((yy-80)**2+(xx-80)**2)
    bf = 1000 - 800*np.exp(-(radius-40)**2/4)
    assert detect_droplets(bf, .5, cfg, 'bf').max() == 1


def test_axes_channels_and_bad_config():
    assert frame_map([{'Z': 2, 'T': 3, 'P': 4}, {}]) == {(4, 2, 3): 0, (0, 0, 0): 1}
    with pytest.raises(ValueError):
        frame_map([{}, {}])
    assert resolve_channel(['6-FAM', 'Cy5'], 'auto', 'fam') == 0
    assert resolve_channel(['6-FAM', 'Cy5'], 'auto', 'bf', True) is None
    with pytest.raises(ValueError):
        resolve_channel(['FAM1', 'FAM2'], 'auto', 'fam')
    with pytest.raises(ValueError):
        resolve_channel(['FAM', 'Cy5'], 'missing', 'bf', True)
    with pytest.raises(ValueError):
        Config(max_timepoints=0).validate()


def test_streamed_multi_position_z_time(monkeypatch, tmp_path):
    """A reader exposing ONLY read_frame ensures no full-array loading path exists."""
    import nd2
    fam, cy5, _ = scene()
    reads = []
    loops = [{'T': t, 'P': p, 'Z': z} for t in range(3) for p in range(2) for z in range(2)]
    class FakeND2:
        sizes = {'T': 3, 'P': 2, 'Z': 2, 'C': 2, 'Y': 160, 'X': 160}
        dtype = np.dtype('uint16')
        attributes = NS(sequenceCount=12, bitsPerComponentSignificant=16)
        metadata = NS(channels=[NS(channel=NS(name='6-FAM')), NS(channel=NS(name='Cy5'))])
        loop_indices = loops
        def __init__(self, path): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def voxel_size(self): return (.5, .5, 4.)
        def read_frame(self, i):
            reads.append(i)
            return np.array([ndi.shift(fam, (loops[i]['T']*2, 0)), cy5+loops[i]['T']*100], dtype=np.uint16)
        def frame_metadata(self, i):
            t = loops[i]['T']*120000
            return NS(channels=[NS(time=NS(relativeTimeMs=t+offset), position=NS(stagePositionUm=NS(z=4*loops[i]['Z']))) for offset in (1000, 21000)])
    monkeypatch.setattr(nd2, 'ND2File', FakeND2)
    monkeypatch.setattr('droplet_analysis.save_overlay', lambda *a: None)
    monkeypatch.setattr('droplet_analysis.save_circle_qc', lambda *a: None)
    monkeypatch.setattr('droplet_analysis.save_center_qc', lambda *a: None)
    path = tmp_path/'fake.nd2'
    path.write_bytes(b'fake')
    out = run(path, tmp_path/'out', Config(droplet_min_diameter_um=15, droplet_max_diameter_um=80, overlay_every=1))
    assert sorted(reads) == list(range(12))
    rows = list(csv.DictReader(open(out/'droplets.csv')))
    assert len(rows) == 12
    assert {r['droplet_id'] for r in rows} == {'1'}
    assert all(float(r['channel_delta_s']) == 20 for r in rows)
    means = sorted({float(r['cy5_whole_mean']) for r in rows})
    assert np.diff(means) == pytest.approx([100., 100.])
    assert json.loads((out/'run.json').read_text())['status'] == 'complete'
    assert len(list((out/'masks').glob('*reference*'))) == 4

    for p in range(2):
        for z in range(2):
            reference = np.load(out/'masks'/f'p{p:03d}_z{z:03d}_reference.npz')['labels']
            for t in range(3):
                mask = np.load(out/'masks'/f'p{p:03d}_z{z:03d}_t{t:05d}_spots.npz')['droplet_labels']
                assert np.array_equal(mask, reference)  # changed FAM position must NOT move the mask
    assert all(r['frame_qc'] == 'fixed_circle_mask' for r in rows)
    assert all(float(r['shift_x_px']) == float(r['shift_y_px']) == 0 for r in rows)
    assert len(list(csv.DictReader(open(out/'circles.csv')))) == 4


def test_circle_fit_recovers_subpixel_geometry():
    original = Circle(7, 55.3, 61.7, 23.8)
    mask = rasterize_circles([original], (120, 120))
    fitted = fit_circles(mask, 60)[0]
    assert fitted.droplet_id == 7 and not fitted.excluded
    assert (fitted.center_y_px, fitted.center_x_px, fitted.fitted_radius_px) == pytest.approx((55.3, 61.7, 23.8), abs=.15)
    assert fitted.fit_rmse_px < .4


def test_unequal_radii_shrink_by_same_maximal_factor():
    circles = [Circle(1, 50, 30, 10), Circle(2, 50, 58.5, 20)]
    resolve_circle_overlaps(circles)
    assert [c.radius_scale for c in circles] == pytest.approx([.95, .95])
    assert sum(c.radius_px for c in circles) == pytest.approx(28.5)
    assert not any(c.excluded for c in circles)
    rasterize_circles(circles, (100, 100))  # no pixel is assigned twice


def test_exact_ten_percent_and_tangent_pixels_are_allowed():
    circles = [Circle(1, 20, 20, 10), Circle(2, 20, 38, 10)]
    resolve_circle_overlaps(circles)
    assert [c.radius_scale for c in circles] == pytest.approx([.9, .9])
    assert not any(c.excluded for c in circles)
    labels = rasterize_circles(circles, (60, 60))
    assert labels[20, 29] == 0  # tangent point is not inside either open disk


def test_nonoverlap_and_initial_tangency_are_unchanged():
    circles = [Circle(1, 20, 20, 10), Circle(2, 20, 40, 10), Circle(3, 70, 70, 5)]
    resolve_circle_overlaps(circles)
    assert all(c.radius_scale == 1 for c in circles)
    rasterize_circles(circles, (100, 100))


def test_impossible_pair_excludes_both_not_only_smaller():
    circles = [Circle(1, 50, 20, 10), Circle(2, 50, 46, 20), Circle(3, 80, 80, 5)]
    resolve_circle_overlaps(circles)
    assert [c.excluded for c in circles] == [True, True, False]
    assert circles[0].unresolved_partner_ids == '2'
    assert circles[1].unresolved_partner_ids == '1'
    labels = rasterize_circles(circles, (100, 100))
    assert set(np.unique(labels)) == {0, 3}


def test_chain_uses_common_maximal_scale_and_is_order_independent():
    from itertools import permutations
    originals = [Circle(1, 30, 20, 10), Circle(2, 30, 39, 10), Circle(3, 30, 57.4, 10)]
    from dataclasses import replace
    for permutation in permutations(originals):
        circles = resolve_circle_overlaps([replace(c) for c in permutation])
        assert all(c.radius_scale == pytest.approx(.92) for c in circles)
        assert all(c.overlap_group == 1 for c in circles)
        rasterize_circles(circles, (90, 90))


def test_impossible_pair_removed_before_recomputing_survivors():
    circles = [Circle(1, 30, 20, 10), Circle(2, 30, 37, 10), Circle(3, 30, 56, 10), Circle(4, 30, 75, 10)]
    resolve_circle_overlaps(circles)
    assert [c.excluded for c in circles] == [True, True, False, False]
    assert [c.radius_scale for c in circles[2:]] == pytest.approx([.95, .95])
    assert all(c.overlap_group == 3 for c in circles[2:])


def test_coincident_circles_and_empty_input():
    circles = resolve_circle_overlaps([Circle(1, 20, 20, 10), Circle(2, 20, 20, 10)])
    assert all(c.excluded for c in circles)
    assert not rasterize_circles(circles, (50, 50)).any()
    assert fit_circles(np.zeros((10, 10), np.int32), 10) == []
    assert resolve_circle_overlaps([]) == []


def test_no_background_from_excluded_water():
    f, c, labels = scene()
    exclusion = np.ones(labels.shape, dtype=bool)
    rows, _, _ = quantify(f, c, labels, .5, Config(), background_exclusion=exclusion)
    assert np.isnan(rows[0]['cy5_background'])
    assert 'insufficient_background' in rows[0]['qc']


def test_old_registration_configs_cannot_move_fixed_masks():
    with pytest.raises(ValueError, match='registration=false'):
        Config(registration=True).validate()


def test_single_pixel_fit_is_excluded_without_aborting():
    labels = np.zeros((9, 9), dtype=np.int32)
    labels[4, 4] = 1
    result = fit_circles(labels, 10)
    assert len(result) == 1 and result[0].excluded


def test_circle_fit_does_not_treat_image_edge_as_a_chord():
    labels = rasterize_circles([Circle(1, 40, 2, 25)], (90, 90))
    c = fit_circles(labels, 50)[0]
    assert not c.excluded
    assert (c.center_y_px, c.center_x_px, c.fitted_radius_px) == pytest.approx((40, 2, 25), abs=.3)


def test_cy5_center_is_independent_of_asymmetric_fam_outline():
    from droplet_analysis import fit_channel_circles
    yy, xx = np.mgrid[:140, :160]
    fam = (((yy-70)**2+(xx-70)**2 < 30**2) | ((yy-70)**2+(xx-101)**2 < 16**2)).astype(np.int32)
    cy5 = ((yy-70)**2+(xx-70)**2 < 32**2).astype(np.int32)
    old = fit_circles(fam, 70)[0]
    expected = fit_circles(cy5, 70)[0]
    new = fit_channel_circles(fam, cy5, 70, .1, cfg=Config(circle_center_method='contour'))[0]
    assert not new.excluded
    assert old.center_x_px > 73
    assert new.center_x_px == expected.center_x_px
    assert new.center_y_px == expected.center_y_px
    assert new.center_source == 'cy5'
    assert new.center_source_label == 1
    assert new.boundary_center_x_px == old.center_x_px


def test_fam_determines_radius_with_cy5_center_held_fixed():
    from droplet_analysis import fit_channel_circles
    yy, xx = np.mgrid[:140, :140]
    cy5 = ((yy-70)**2+(xx-70)**2 < 40**2).astype(np.int32)
    radii = []
    for radius in (20, 30):
        fam = ((yy-70)**2+(xx-70)**2 < radius**2).astype(np.int32)
        c = fit_channel_circles(fam, cy5, 70, .1, cfg=Config(circle_center_method='contour'))[0]
        assert not c.excluded
        assert (c.center_y_px, c.center_x_px) == pytest.approx((70, 70), abs=.01)
        assert c.fitted_radius_px == pytest.approx(radius, abs=.2)
        radii.append(c.fitted_radius_px)
    assert radii[1]-radii[0] == pytest.approx(10, abs=.2)


def test_unmatched_cy5_center_does_not_fall_back_to_fam():
    from droplet_analysis import fit_channel_circles
    _, _, fam = scene()
    c = fit_channel_circles(fam, np.zeros_like(fam), 100, .1, cfg=Config(circle_center_method='contour'))[0]
    assert c.excluded and c.exclusion_reason == 'no_unique_cy5_center'
    assert np.isnan(c.center_x_px) and np.isnan(c.center_y_px)
    assert not rasterize_circles([c], fam.shape).any()


def test_ambiguous_matches_never_share_one_cy5_center():
    from droplet_analysis import match_center_regions
    fam = np.zeros((20, 30), dtype=np.int32)
    fam[5:15, 5:15] = 1
    fam[5:15, 15:25] = 2
    cy5 = (fam > 0).astype(np.int32)
    # Exact mutual tie: neither droplet is guessed.
    assert match_center_regions(fam, cy5, .1) == {}
    cy5[:, 20:] = 0
    matches = match_center_regions(fam, cy5, .1)
    assert list(matches) == [1]
    assert len({m[0] for m in matches.values()}) == len(matches)


def test_disjoint_regions_never_match_and_center_config_is_validated():
    from droplet_analysis import match_center_regions
    a = np.zeros((20, 20), dtype=np.int32)
    b = a.copy()
    a[:5, :5] = 1
    b[15:, 15:] = 1
    assert match_center_regions(a, b, .1) == {}
    with pytest.raises(ValueError):
        Config(circle_center_source='FAM').validate()
    with pytest.raises(ValueError):
        Config(center_match_min_iou=0).validate()


def peak_scene():
    yy, xx = np.mgrid[:220, :220]
    labels = ((yy-110)**2+(xx-110)**2 < 60**2).astype(np.int32)
    image = 30+1000*np.exp(-((yy-103.7)**2+(xx-117.2)**2)/(2*23**2))
    return yy, xx, labels, image


def test_peak_follows_brightness_summit_not_contour_or_fam():
    from droplet_analysis import fit_channel_circles
    yy, xx, cy5_labels, image = peak_scene()
    cfg = Config(boundary_downsample=2)
    for fam_radius, fam_x in ((48, 110), (58, 114)):
        fam = ((yy-110)**2+(xx-fam_x)**2 < fam_radius**2).astype(np.int32)
        c = fit_channel_circles(fam, cy5_labels, 100, .1, cy5_image=image, px=.5, cfg=cfg)[0]
        assert not c.excluded
        assert (c.center_y_px, c.center_x_px) == pytest.approx((103.7, 117.2), abs=.15)
        assert (c.cy5_contour_center_y_px, c.cy5_contour_center_x_px) == pytest.approx((110, 110), abs=.1)
        assert c.center_method == 'smoothed_peak'
        assert c.fitted_radius_px == fit_circles(fam, 100, {1: (c.center_y_px, c.center_x_px)})[0].fitted_radius_px
    # Move only the Cy5 mound, leaving all segmentation labels identical.
    moved = 30+1000*np.exp(-((yy-113.7)**2+(xx-107.2)**2)/(2*23**2))
    c = fit_channel_circles(fam, cy5_labels, 100, .1, cy5_image=moved, px=.5, cfg=cfg)[0]
    assert (c.center_y_px, c.center_x_px) == pytest.approx((113.7, 107.2), abs=.15)


def test_peak_rejects_hot_pixel_in_favor_of_broad_mound():
    from droplet_analysis import estimate_peak_centers
    yy, xx, labels, image = peak_scene()
    image += 100000*np.exp(-((yy-130)**2+(xx-140)**2)/.7)
    c = estimate_peak_centers(image, labels, .5, Config(boundary_downsample=2))[1]
    assert not c.failure
    assert (c.center_y_px, c.center_x_px) == pytest.approx((103.7, 117.2), abs=.6)


def test_peak_isolated_from_labeled_bright_neighbor():
    from droplet_analysis import estimate_peak_centers
    yy, xx, labels, image = peak_scene()
    neighbor = (yy-110)**2+(xx-198)**2 < 26**2
    labels[neighbor] = 2
    image[neighbor] += 100000
    c = estimate_peak_centers(image, labels, .5, Config(boundary_downsample=2))[1]
    assert not c.failure
    assert (c.center_y_px, c.center_x_px) == pytest.approx((103.7, 117.2), abs=.3)


def test_no_peak_signal_is_excluded_without_contour_fallback():
    from droplet_analysis import fit_channel_circles
    _, _, labels, image = peak_scene()
    c = fit_channel_circles(labels, labels, 100, .1, cy5_image=np.full_like(image, 30))[0]
    assert c.excluded and c.exclusion_reason == 'cy5_peak_no_signal'
    assert np.isnan(c.center_x_px)
    with pytest.raises(ValueError, match='cy5_image'):
        fit_channel_circles(labels, labels, 100, .1)


def test_peak_at_image_edge_is_excluded():
    from droplet_analysis import estimate_peak_centers
    yy, xx = np.mgrid[:120, :120]
    labels = ((yy-60)**2+xx**2 < 40**2).astype(np.int32)
    image = 30+1000*np.exp(-((yy-60)**2+xx**2)/(2*20**2))
    c = estimate_peak_centers(image, labels, .5, Config(boundary_downsample=2))[1]
    assert c.failure == 'cy5_peak_on_boundary'


def test_flat_top_is_flagged_and_not_arbitrary_first_pixel():
    from droplet_analysis import estimate_peak_centers
    _, _, labels, _ = peak_scene()
    image = np.where(labels, 1000., 30.)
    cfg = Config(boundary_downsample=1, center_peak_smooth_fraction=.08)
    c = estimate_peak_centers(image, labels, .5, cfg)[1]
    assert not c.failure
    assert 'broad_peak' in c.qc and 'tied_peak' in c.qc
    assert (c.center_y_px, c.center_x_px) == pytest.approx((110, 110), abs=.1)


def test_equal_separated_peaks_are_not_averaged_into_a_valley():
    from droplet_analysis import estimate_peak_centers
    yy, xx, labels, _ = peak_scene()
    image = 30+1000*(np.exp(-((yy-110)**2+(xx-85)**2)/80)+np.exp(-((yy-110)**2+(xx-135)**2)/80))
    c = estimate_peak_centers(image, labels, .5, Config(boundary_downsample=1, center_peak_smooth_fraction=.1))[1]
    assert c.failure == 'cy5_peak_ambiguous'


def test_peak_parameters_and_shapes_are_validated():
    from droplet_analysis import estimate_peak_centers
    for values in ({'circle_center_method': 'centroid'}, {'center_peak_smooth_fraction': 0},
                   {'center_peak_smooth_fraction': 2}, {'center_peak_smooth_fraction': float('nan')},
                   {'center_peak_min_smooth_um': -1}, {'center_peak_min_smooth_um': float('nan')}):
        with pytest.raises(ValueError):
            Config(**values).validate()
    with pytest.raises(ValueError, match='matching 2D'):
        estimate_peak_centers(np.zeros((5, 6)), np.zeros((5, 5)), .5, Config())
    assert estimate_peak_centers(np.zeros((5, 5)), np.zeros((5, 5), dtype=np.int32), .5, Config()) == {}
