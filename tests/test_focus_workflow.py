import csv
import json
from pathlib import Path
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

from droplet_analysis import Config, Circle, rasterize_circles, run
from droplet_focus import focus_regions, score_brightfield, choose_focus, select_focus
from plot_droplet_timeseries import make_plots, sample_summary, SUMMARY_METRICS
from run_local_droplets import parse_sample_groups, main


def scene(z, targets):
    y,x = np.mgrid[:128,:224]
    fam = np.full(y.shape,100.)
    cy5 = np.full(y.shape,30.)
    bf = np.full(y.shape,2000.)
    for cx,target in zip((60,164), targets):
        disk = (y-64)**2+(x-cx)**2 < 30**2
        fam[disk] = 500
        fam += 1000*np.exp(-((y-64)**2+(x-cx)**2)/5)
        cy5 += 900*np.exp(-((y-64)**2+(x-cx)**2)/400)
        bf -= 700*ndi.gaussian_filter(disk.astype(float), .6+abs(z-target)*2.5)
    return np.array([fam,cy5,bf],dtype=np.uint16)


def install_reader(monkeypatch,tmp_path,channels=3,missing=None,common_focus=False):
    import nd2
    loops = [{'T':t,'P':p,'Z':z} for t in range(3) for p in range(4) for z in range(3)
             if (p,z,t) != missing]
    reads, refs = [], []
    class Fake:
        sizes = {'T':3,'P':4,'Z':3,'C':channels,'Y':128,'X':224}
        dtype = np.dtype('uint16')
        attributes = NS(sequenceCount=len(loops),bitsPerComponentSignificant=16)
        metadata = NS(channels=[NS(channel=NS(name=n)) for n in ['FAM','Cy5','Bright field'][:channels]])
        loop_indices = loops
        def __init__(self,path): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def voxel_size(self): return (.5,.5,4.)
        def read_frame(self,i):
            assert all(r() is None for r in refs), 'Previous CYX frame retained'
            a = loops[i]
            targets = [(a['T']+a['P']+d)%3 for d in ((0,0) if common_focus else (0,1))]
            frame = scene(a['Z'],targets)[:channels].copy()
            refs.append(weakref.ref(frame)); reads.append((a['P'],a['Z'],a['T']))
            return frame
        def frame_metadata(self,i):
            a = loops[i]
            time = a['T']*120000+a['P']*10000+a['Z']*1000
            return NS(channels=[NS(time=NS(relativeTimeMs=time+dt),position=NS(stagePositionUm=NS(z=4*a['Z'])))
                                for dt in (0,200,400)[:channels]])
    monkeypatch.setattr(nd2,'ND2File',Fake)
    for name in ('save_overlay','save_circle_qc','save_center_qc'):
        monkeypatch.setattr('droplet_analysis.'+name,lambda *args:None)
    path = tmp_path/'synthetic.nd2'; path.write_bytes(b'synthetic')
    return path, reads


def config(**kwargs):
    return Config(focus_mode='droplet',focus_channel='bf',droplet_min_diameter_um=15,
                  droplet_max_diameter_um=80,boundary_downsample=2,overlay_every=1,**kwargs)


def test_bf_metric_recovers_distinct_foci_and_ignores_fluorescence():
    cfg = config()
    circles = [Circle(i,64,x,30) for i,x in ((1,60),(2,164))]
    labels = rasterize_circles(circles,(128,224))
    regions = focus_regions(circles,labels,.5,cfg)
    matrix = np.array([score_brightfield(scene(z,(0,2))[2],regions,.5,cfg) for z in range(3)])
    assert np.argmax(matrix,axis=0).tolist() == [0,2]
    assert np.isnan(score_brightfield(np.ones(labels.shape),regions,.5,cfg)).all()


def test_hysteresis_and_ambiguous_or_missing_scores_are_explicit():
    choice = choose_focus([0,1,2],[1,1.03,.5],0,1,.05)
    assert choice['z_index'] == 0 and choice['focus_best_z_index'] == 1
    assert 'focus_hysteresis' in choice['focus_qc'] and 'focus_ambiguous' in choice['focus_qc']
    assert choose_focus([0,1,2],[1,2,.5],0,1,.05)['z_index'] == 1
    assert choose_focus([0,1,2],[1,1,1],None,1,.05)['z_index'] == 1
    invalid = choose_focus([0,2],[np.nan,np.nan],1,1,.05)
    assert invalid['z_index'] in (0,2) and 'focus_uninformative' in invalid['focus_qc']
    assert 'focus_insufficient_candidates' in choose_focus([0,1],[0,1],None,0,.05)['focus_qc']


def test_frame_focus_uses_equal_normalized_droplet_scores():
    cfg = Config(focus_mode='frame')
    matrix = np.array([[1,10,1],[100,1000,100],[np.nan,np.nan,np.nan]])
    result, scope = select_focus([0,1,2],matrix,[1,2,3],{},1,cfg)
    assert {x['z_index'] for x in result.values()} == {1}
    assert scope == pytest.approx([.1,1,.1])


def test_streamed_focus_keeps_ids_and_groups_samples(monkeypatch,tmp_path):
    path, reads = install_reader(monkeypatch,tmp_path)
    cfg = config(positions=[0,1,2,3],z_indices=[0,1,2],
                 position_samples={'0':'Sample1','1':'Sample1','2':'Sample2','3':'Sample2'})
    out = run(path,tmp_path,cfg)
    rows = pd.read_csv(out/'droplets.csv')
    assert len(rows) == 24
    assert rows.track_z_index.eq(1).all()
    assert rows.groupby(['position','droplet_id']).size().eq(3).all()
    for row in rows.itertuples():
        expected = (row.position+row.time_index+row.droplet_id-1)%3
        assert row.z_index == expected
        assert row.sample_id == ('Sample1' if row.position < 2 else 'Sample2')
        assert row.fam_time_s == pytest.approx(row.time_index*120+row.position*10+expected)
        assert row.cy5_time_s-row.fam_time_s == pytest.approx(.2)
    # 3 focus reads + 2 unique selected-Z reads per T, plus one anchor per XY.
    assert len(reads) == 4*(3*5+1)
    timings = pd.read_csv(out/'timings.csv')
    assert timings.frame_reads.sum() == len(reads)
    assert timings.selected_z_count.eq(2).all()
    scores = pd.read_csv(out/'focus_scores.csv')
    assert len(scores) == 72 and scores.selected.sum() == 24
    selections = pd.read_csv(out/'focus_selection.csv')
    assert len(selections) == 24
    for p in range(4):
        anchor = np.load(out/'masks'/f'p{p:03d}_z001_reference.npz')['labels']
        for mask_path in (out/'masks').glob(f'p{p:03d}_*spots.npz'):
            with np.load(mask_path) as m:
                assert np.array_equal(anchor,m['droplet_labels'])
                assert len(m['measured_droplet_ids']) == 1
    report = make_plots(out)
    assert json.loads((report/'report.json').read_text())['plots'] == 8
    hist = pd.read_csv(report/'size_histograms.csv')
    assert hist.groupby(['position','droplet_id']).time_index.nunique().eq(3).all()
    assert hist.track_z_index.eq(1).all()
    assert hist.groupby(['position','droplet_id']).z_index.nunique().eq(3).all()
    summary = pd.read_csv(report/'sample_summary'/'sample_summary.csv')
    assert len(summary) == 6 and summary.n_xy.eq(2).all() and summary.n_droplets.eq(4).all()
    import os, shutil
    if os.environ.get('FOCUS_TEST_OUTPUT'):
        shutil.copytree(out,Path(os.environ['FOCUS_TEST_OUTPUT'])/'synthetic_focus',dirs_exist_ok=True)


def test_common_frame_focus_and_subset_reads(monkeypatch,tmp_path):
    path, reads = install_reader(monkeypatch,tmp_path,common_focus=True)
    cfg = config(positions=[2],max_timepoints=2)
    cfg.focus_mode = 'frame'
    out = run(path,tmp_path,cfg)
    rows = pd.read_csv(out/'droplets.csv')
    assert len(rows) == 4
    assert rows.groupby('time_index').z_index.nunique().eq(1).all()
    assert rows[rows.time_index == 0].z_index.eq(2).all()
    assert rows[rows.time_index == 1].z_index.eq(0).all()
    assert len(reads) == 1+2*4
    assert all(p == 2 and t < 2 for p,z,t in reads)


def test_missing_plane_is_flagged_without_reading_absent_coordinates(monkeypatch,tmp_path):
    path, reads = install_reader(monkeypatch,tmp_path,missing=(0,2,1))
    out = run(path,tmp_path,config(positions=[0],max_timepoints=2))
    rows = pd.read_csv(out/'droplets.csv')
    assert len(rows) == 4
    assert rows[rows.time_index == 1].focus_qc.str.contains('focus_missing_z').all()
    assert (0,2,1) not in reads


def test_no_bf_fails_before_image_reads(monkeypatch,tmp_path):
    path, reads = install_reader(monkeypatch,tmp_path,channels=2)
    with pytest.raises(ValueError,match='requires a Bright field'):
        run(path,tmp_path,config())
    assert reads == []


def test_empty_reference_produces_explicit_frame_status_and_empty_report(monkeypatch,tmp_path):
    path, _ = install_reader(monkeypatch,tmp_path)
    monkeypatch.setattr('droplet_analysis.fit_channel_circles',lambda *args,**kwargs:[])
    out = run(path,tmp_path,config(positions=[0],max_timepoints=1))
    frames = pd.read_csv(out/'frames.csv')
    assert len(frames) == 1 and frames.status.iloc[0] == 'no_droplets'
    assert pd.read_csv(out/'droplets.csv').empty
    report = make_plots(out)
    status = json.loads((report/'report.json').read_text())
    assert status['status'] == 'complete' and status['plots'] == 0


def test_sample_average_weights_fields_equally_and_keeps_missing_sizes(tmp_path):
    import sqlite3
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    for p,n,value in ((0,1,0.),(1,3,10.)):
        for did in range(n):
            row = dict(sample_id='test',position=p,track_z_index=1,time_index=0,
                       droplet_id=did,fam_time_s=100,cy5_time_s=101)
            row.update({m:value for m in SUMMARY_METRICS})
            row['condensate_diameter_median_um'] = None
            rows.append(row)
    with sqlite3.connect(':memory:') as db:
        pd.DataFrame(rows).to_sql('droplets',db,index=False)
        sample_summary(db,tmp_path,plt)
    result = pd.read_csv(tmp_path/'sample_summary'/'sample_summary.csv').iloc[0]
    assert result.condensate_count_2d == 5.  # Pooled droplets would give 7.5.
    assert result.n_xy == 2 and result.n_droplets == 4
    assert np.isnan(result.condensate_diameter_median_um)
    assert result.n_xy_condensate_diameter_median_um == 0


def test_cli_mapping_and_full_time_selection(monkeypatch,tmp_path):
    import run_local_droplets as local
    seen = []
    monkeypatch.setattr(local,'inspect_nd2',lambda p:dict(sizes=dict(P=4,Z=7,T=31)))
    monkeypatch.setattr(local,'run',lambda p,o,cfg:seen.append(cfg) or tmp_path)
    main(['fake.nd2','--sample-groups','Sample1=0,1;Sample2=2,3','--focus','droplet','--first','all','--no-plots'])
    cfg = seen[-1]
    assert cfg.positions == [0,1,2,3] and cfg.z_indices == list(range(7))
    assert cfg.max_timepoints is None and cfg.position_samples['3'] == 'Sample2'
    main(['fake.nd2','--position','0','--first','3','--z','3','--no-plots'])
    assert seen[-1].focus_mode == 'fixed' and seen[-1].z_indices == [3]
    assert seen[-1].positions == [0] and seen[-1].max_timepoints == 3
    with pytest.raises(ValueError):
        parse_sample_groups('Sample1=0,1;Sample2=1,2')
    with pytest.raises(SystemExit):
        main(['fake.nd2','--positions','0,4','--no-plots'])


@pytest.mark.parametrize('kwargs',[
    {'focus_mode':'fam'},{'focus_band_um':0},{'focus_smooth_um':np.nan},
    {'focus_downsample':0},{'focus_switch_margin':1},{'focus_reference_z':-1},
    {'positions':[0,0]},{'position_samples':{'0':''}},
])
def test_invalid_focus_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()
