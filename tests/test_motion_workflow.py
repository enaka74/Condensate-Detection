import json
from pathlib import Path
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

from droplet_analysis import Config,Circle,rasterize_circles,run
from droplet_focus import focus_regions,score_cy5
from droplet_motion import MotionTracker,reject_collisions,shifted_labels
from plot_droplet_timeseries import make_plots


def acquisition(t,z,p=0,lost=False):
    y,x = np.mgrid[:220,:340]
    fam,cy5 = np.full(y.shape,100.),np.full(y.shape,30.)
    centers = []
    for i,(yy,xx,r) in enumerate(((75,70,28),(140,250,32))):
        cy,cx = yy+3*t+(.5*t if i else 0),xx-2*t+(t if i else 0)
        centers.append((cy,cx))
        rr = ((y-cy)**2+(x-cx)**2)/r**2
        water = rr < 1
        fam += 400*water
        if t > 0:
            fam += 1000*np.exp(-((y-cy)**2+(x-cx)**2)/5)
        height = np.sqrt(np.maximum(1-rr,0))
        target = (t+i+p)%3
        amplitude = (650 if i == 0 else 800)*(1+.3*np.sin(t+i))
        if lost and t == 2 and i == 0:
            amplitude = 0
        cy5 += amplitude*ndi.gaussian_filter(height,.7+3.5*abs(z-target))
    return np.array([fam,cy5],dtype=np.uint16),centers


def cfg(**kwargs):
    return Config(focus_mode='droplet',focus_channel='cy5',tracking_mode='local',
                  bf_channel='none',droplet_min_diameter_um=15,droplet_max_diameter_um=80,
                  boundary_downsample=2,overlay_every=1,**kwargs)


def reader(monkeypatch,tmp_path,lost=False):
    import nd2
    loops = [{'P':p,'T':t,'Z':z} for t in range(4) for p in range(2) for z in range(3)]
    reads,refs = [],[]
    class Fake:
        sizes = dict(T=4,P=2,Z=3,C=2,Y=220,X=340)
        dtype = np.dtype('uint16')
        attributes = NS(sequenceCount=len(loops),bitsPerComponentSignificant=16)
        metadata = NS(channels=[NS(channel=NS(name=n)) for n in ('FAM','Cy5')])
        loop_indices = loops
        def __init__(self,path): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def voxel_size(self): return (.5,.5,4.)
        def read_frame(self,index):
            assert all(r() is None for r in refs),'A previous ND2 frame was retained'
            a = loops[index]
            image,_ = acquisition(a['T'],a['Z'],a['P'],lost)
            reads.append((a['P'],a['Z'],a['T'])); refs.append(weakref.ref(image))
            return image
        def frame_metadata(self,index):
            a = loops[index]
            time = a['T']*120000+a['P']*10000+a['Z']*1000
            return NS(channels=[NS(time=NS(relativeTimeMs=time+dt),position=NS(stagePositionUm=NS(z=4*a['Z']))) for dt in (0,200)])
    monkeypatch.setattr(nd2,'ND2File',Fake)
    for name in ('save_overlay','save_circle_qc','save_center_qc'):
        monkeypatch.setattr('droplet_analysis.'+name,lambda *args:None)
    p = tmp_path/'moving.nd2'; p.write_bytes(b'synthetic')
    return p,reads


def test_cy5_focus_is_amplitude_invariant_and_rejects_low_signal():
    circles = [Circle(1,75,70,28),Circle(2,140,250,32)]
    regions = focus_regions(circles,rasterize_circles(circles,(220,340)),.5,cfg())
    scores = []
    for z in range(3):
        image,_ = acquisition(0,z)
        original = score_cy5(image[1],regions,.5,cfg())
        scaled = score_cy5((image[1].astype(float)-30)*2.1+125,regions,.5,cfg())
        assert scaled == pytest.approx(original,rel=1e-4)
        scores.append(original)
    assert np.argmax(scores,axis=0).tolist() == [0,1]
    assert np.isnan(score_cy5(np.full((220,340),30),regions,.5,cfg())).all()


def test_global_and_individual_motion_keep_fixed_radii():
    image,_ = acquisition(0,1)
    circles = [Circle(1,75,70,28),Circle(2,140,250,32)]
    tracker = MotionTracker(circles,image[1],.5,cfg())
    for t in (1,2,3):
        image,expected = acquisition(t,1)
        state = tracker.start_frame(image[1])
        found,quality = tracker.locate(image[1],state)
        assert state['valid']
        for c,center in zip(found,expected):
            assert quality[c.droplet_id]['tracking_valid'],quality
            assert (c.center_y_px,c.center_x_px) == pytest.approx(center,abs=.6)
            assert c.radius_px == circles[c.droplet_id-1].radius_px
        tracker.commit(found,quality)
    assert abs(quality[1]['shift_y_px'])*.5 > cfg().tracking_local_max_shift_um


def test_local_limit_and_dark_drop_do_not_become_valid_matches():
    image,_ = acquisition(0,1)
    circles = [Circle(1,75,70,28),Circle(2,140,250,32)]
    tracker = MotionTracker(circles,image[1],.5,cfg())
    state = tracker.start_frame(initial=True)
    shifted = ndi.shift(image[1],(16,0),order=1)
    found,result = tracker.locate(shifted,state)
    assert not result[1]['tracking_valid']
    dark = np.full(image[1].shape,30)
    _,result = tracker.locate(dark,state)
    assert all(not x['tracking_valid'] for x in result.values())
    assert all('tracking_low_signal' in x['tracking_qc'] for x in result.values())
    # Global displacement limits are separate from the local residual limit.
    failure = tracker.start_frame(ndi.shift(image[1],(40,0),order=1))
    assert not failure['valid']


def test_overlap_rejects_both_and_does_not_shrink_or_overwrite():
    circles = [Circle(1,50,50,15),Circle(2,50,75,15)]
    results = {i:dict(tracking_valid=1,tracking_qc='') for i in (1,2)}
    reject_collisions(circles,results,(100,150))
    assert all(not r['tracking_valid'] and 'tracking_overlap' in r['tracking_qc'] for r in results.values())
    assert all(c.radius_px == 15 for c in circles)
    assert np.any(shifted_labels(circles,(100,150)) == -1)


def test_streamed_cy5_motion_focus_and_missing_measurements(monkeypatch,tmp_path):
    path,reads = reader(monkeypatch,tmp_path,lost=True)
    out = run(path,tmp_path,cfg(positions=[0,1],position_samples={'0':'Sample1','1':'Sample1'}))
    rows = pd.read_csv(out/'droplets.csv')
    assert len(rows) == 16
    assert rows.bf_time_s.isna().all()
    assert rows.groupby(['position','droplet_id']).circle_radius_um.nunique().eq(1).all()
    truth_id = {(r.position,r.droplet_id):int(r.circle_center_x_px > 150)
                for r in rows[rows.time_index == 0].itertuples()}
    lost_ids = {p:did for (p,did),i in truth_id.items() if i == 0}
    for row in rows.itertuples():
        i = truth_id[row.position,row.droplet_id]
        if row.time_index == 2 and i == 0:
            assert row.tracking_valid == 0 and np.isnan(row.condensate_count_2d)
            assert np.isnan(row.cy5_whole_mean_bgcorrected)
            continue
        assert row.tracking_valid == 1,(row.position,row.time_index,row.droplet_id,row.tracking_qc)
        _,expected = acquisition(row.time_index,row.z_index,row.position,lost=True)
        assert (row.circle_center_y_px,row.circle_center_x_px) == pytest.approx(expected[i],abs=.7)
        assert row.z_index == (row.time_index+row.position+i)%3
        raw,_ = acquisition(row.time_index,row.z_index,row.position,lost=True)
        circle = Circle(1,row.circle_center_y_px,row.circle_center_x_px,row.circle_radius_um/.5)
        mask = rasterize_circles([circle],raw.shape[1:]) > 0
        assert row.cy5_whole_mean == pytest.approx(float(raw[1][mask].mean()),rel=1e-6)
    assert rows[rows.time_index == 0].condensate_count_2d.eq(0).all()
    tracks = pd.read_csv(out/'tracking.csv')
    assert len(tracks) == len(rows)
    scores = pd.read_csv(out/'focus_scores.csv')
    assert scores.bf_score.isna().all() and scores.focus_channel.eq('cy5').all()
    assert set(reads) == {(p,z,t) for p in (0,1) for z in (0,1,2) for t in range(4)}
    manifest = json.loads((out/'run.json').read_text())
    assert manifest['channels']['bf'] is None
    assert manifest['mask_mode'] == 'tracked_centers_fixed_radii'
    assert manifest['timing']['frame_reads'] == len(reads)
    objects = pd.read_csv(out/'condensates.csv')
    for p,did in lost_ids.items():
        assert objects[(objects.time_index == 2) & (objects.droplet_id == did) & (objects.position == p)].empty
    report = make_plots(out)
    assert json.loads((report/'report.json').read_text())['plots'] == 4
    hist = pd.read_csv(report/'size_histograms.csv')
    for p,did in lost_ids.items():
        assert hist[(hist.time_index == 2) & (hist.droplet_id == did) & (hist.position == p)]['count'].isna().all()
    assert hist[hist.time_index == 0]['count'].eq(0).all()
    xy = pd.read_csv(report/'sample_summary'/'xy_summary.csv')
    assert xy[xy.time_index == 2].n_valid_condensate_count_2d.eq(1).all()
    import os,shutil
    if os.environ.get('MOTION_TEST_OUTPUT'):
        shutil.copytree(out,Path(os.environ['MOTION_TEST_OUTPUT'])/'synthetic_motion',dirs_exist_ok=True)


def test_fixed_z_tracking_does_not_require_stack_or_bf(monkeypatch,tmp_path):
    path,reads = reader(monkeypatch,tmp_path)
    settings = cfg(positions=[0],z_indices=[1],max_timepoints=2)
    settings.focus_mode = 'fixed'
    out = run(path,tmp_path,settings)
    rows = pd.read_csv(out/'droplets.csv')
    assert len(rows) == 4 and rows.tracking_valid.eq(1).all()
    assert reads == [(0,1,0),(0,1,1)]


@pytest.mark.parametrize('kw',[{'focus_channel':'fam'},{'tracking_mode':'free'},
    {'tracking_downsample':0},{'tracking_neighbor_fraction':.5},
    {'tracking_local_max_shift_um':np.nan},{'tracking_min_correlation':0}])
def test_tracking_settings_validation(kw):
    with pytest.raises(ValueError):
        Config(**kw).validate()
