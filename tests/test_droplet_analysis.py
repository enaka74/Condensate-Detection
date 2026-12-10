import csv
import json
from types import SimpleNamespace as NS

import numpy as np
from scipy import ndimage as ndi
import pytest

from droplet_analysis import (Config, detect_droplets, frame_map, quantify,
                              read_plane, register_labels, resolve_channel, run, small_image)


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


def test_registration_correct_direction_and_rejection():
    f, _, labels = scene()
    cfg = Config(boundary_downsample=2, max_shift_um=5)
    ref = small_image(f, 2)
    current = ndi.shift(f, (4, -2), order=0)
    moved, motion, flag = register_labels(ref, current, labels, .5, cfg)
    assert motion == pytest.approx((4, -2), abs=.5)
    assert np.array_equal(moved, ndi.shift(labels, (4, -2), order=0))
    assert flag == ''
    moved, _, flag = register_labels(ref, ndi.shift(f, (25, 0)), labels, .5, cfg)
    assert moved is None and flag == 'registration_failed'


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
            return np.array([fam, cy5+loops[i]['T']*100], dtype=np.uint16)
        def frame_metadata(self, i):
            t = loops[i]['T']*120000
            return NS(channels=[NS(time=NS(relativeTimeMs=t+offset), position=NS(stagePositionUm=NS(z=4*loops[i]['Z']))) for offset in (1000, 21000)])
    monkeypatch.setattr(nd2, 'ND2File', FakeND2)
    monkeypatch.setattr('droplet_analysis.save_overlay', lambda *a: None)
    path = tmp_path/'fake.nd2'
    path.write_bytes(b'fake')
    out = run(path, tmp_path/'out', Config(registration=False, droplet_min_diameter_um=15, droplet_max_diameter_um=80))
    assert sorted(reads) == list(range(12))
    rows = list(csv.DictReader(open(out/'droplets.csv')))
    assert len(rows) == 12
    assert {r['droplet_id'] for r in rows} == {'1'}
    assert all(float(r['channel_delta_s']) == 20 for r in rows)
    means = sorted({float(r['cy5_whole_mean']) for r in rows})
    assert np.diff(means) == pytest.approx([100., 100.])
    assert json.loads((out/'run.json').read_text())['status'] == 'complete'
    assert len(list((out/'masks').glob('*reference*'))) == 4
