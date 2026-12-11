import csv
import json
from pathlib import Path
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from droplet_analysis import Config, localization_metrics, run
from run_local_droplets import resolve_z
from plot_droplet_timeseries import make_plots


def test_localization_has_uniform_baseline_and_responds_to_concentration():
    interior=np.ones((10,10),bool)
    dense=np.zeros_like(interior); dense[:2,:2]=True
    f=np.full((10,10),110.)
    assert localization_metrics(f,interior,dense,10)==pytest.approx((.04,.05))
    f[dense]=1010
    d,t=localization_metrics(f,interior,dense,10)
    assert d==pytest.approx(4000/13600)
    assert t==pytest.approx(4100/13600)
    assert localization_metrics(f,interior,np.zeros_like(dense),10)[0]==0
    assert all(np.isnan(localization_metrics(f,interior,dense,np.nan)))
    assert all(np.isnan(localization_metrics(f,interior,dense,2000)))
    # Fractional cutoff: a uniform 13-pixel region still gives exactly 5%.
    a=np.ones((1,13),bool)
    assert localization_metrics(np.full(a.shape,100.),a,a,0)==pytest.approx((1,.05))


def test_z_selection():
    assert resolve_z('middle',7)==[3]
    assert resolve_z('all',3)==[0,1,2]
    assert resolve_z('0,2',3)==[0,2]
    for value in ('-1','3','1,1',''):
        with pytest.raises(ValueError): resolve_z(value,3)


def test_selected_ten_frames_release_images_and_produce_plots(monkeypatch,tmp_path):
    """Only selected P/Z/T frames are read; reader supplies no whole-array API."""
    import nd2
    y,x=np.mgrid[:120,:120]
    roi=(y-60)**2+(x-60)**2<35**2
    f=np.where(roi,500,100).astype(np.float32)
    c=30+900*np.exp(-((y-60)**2+(x-60)**2)/500)
    loops=[{'T':t,'P':p,'Z':z} for t in range(12) for p in range(2) for z in range(3)]
    reads=[]
    refs=[]
    class Fake:
        sizes={'T':12,'P':2,'Z':3,'C':2,'Y':120,'X':120}
        dtype=np.dtype('uint16')
        attributes=NS(sequenceCount=72,bitsPerComponentSignificant=16)
        metadata=NS(channels=[NS(channel=NS(name='FAM')),NS(channel=NS(name='Cy5'))])
        loop_indices=loops
        def __init__(self,path): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def voxel_size(self): return (.5,.5,4.)
        def read_frame(self,i):
            assert all(r() is None for r in refs), 'Previous acquisition array retained'
            reads.append(i)
            t=loops[i]['T']
            fam=f.copy()
            if t>0: fam+=1000*np.exp(-((y-60)**2+(x-60)**2)/5)
            a=np.array([fam,c+t*10],dtype=np.uint16)
            refs.append(weakref.ref(a))
            return a
        def frame_metadata(self,i):
            t=loops[i]['T']*120000
            return NS(channels=[NS(time=NS(relativeTimeMs=t+dt),position=NS(stagePositionUm=NS(z=loops[i]['Z']*4))) for dt in (1000,21000)])
    monkeypatch.setattr(nd2,'ND2File',Fake)
    for name in ('save_overlay','save_circle_qc','save_center_qc'):
        monkeypatch.setattr('droplet_analysis.'+name,lambda *a:None)
    p=tmp_path/'fake.nd2'; p.write_bytes(b'test')
    out=run(p,tmp_path,Config(positions=[0],z_indices=[1],max_timepoints=10,overlay_every=1,
                            droplet_min_diameter_um=15,droplet_max_diameter_um=80))
    assert reads==[i for i,a in enumerate(loops) if a['P']==0 and a['Z']==1 and a['T']<10]
    rows=list(csv.DictReader(open(out/'droplets.csv')))
    assert len(rows)==10
    assert float(rows[0]['fam_condensate_signal_fraction'])==0
    assert np.isnan(float(rows[0]['condensate_diameter_median_um']))
    assert float(rows[1]['fam_condensate_signal_fraction'])>0
    masks=[np.load(p)['droplet_labels'] for p in sorted((out/'masks').glob('*spots*'))]
    assert all(np.array_equal(masks[0],m) for m in masks)
    report=make_plots(out)
    assert json.loads((report/'report.json').read_text())['status']=='complete'
    assert len(list(report.glob('*.png')))==1
    hist=list(csv.DictReader(open(report/'size_histograms.csv')))
    assert len(hist)==320
    assert sum(int(r['count']) for r in hist if r['time_index']=='0')==0
    assert all(r['fraction_of_detected_condensates']=='nan' for r in hist if r['time_index']=='0')
    for t in range(1,10):
        assert sum(int(r['count']) for r in hist if r['time_index']==str(t))==int(rows[t]['condensate_count_2d'])
    assert not list(report.glob('plot_tables_*'))
    # Make a persistent test fixture only when explicitly requested by the test caller.
    import os, shutil
    if os.environ.get('LOCAL_WORKFLOW_TEST_OUTPUT'):
        shutil.copytree(out,Path(os.environ['LOCAL_WORKFLOW_TEST_OUTPUT'])/'synthetic_test',dirs_exist_ok=True)


def test_plot_continues_past_droplet_with_only_missing_measurements(tmp_path):
    """SQLite returns object/None for a per-droplet column containing only NULL.

    Keep a detected droplet before AND after the empty one, matching a crash
    partway through a report rather than an entirely empty experiment.
    """
    import pandas as pd
    (tmp_path/'run.json').write_text(json.dumps(dict(status='complete',config={'spot_max_diameter_um':8})))
    rows=[]; objects=[]
    for did in (1,2,3):
        for t in (0,1):
            empty=did==2
            rows.append(dict(position=0,z_index=3,droplet_id=did,time_index=t,
                             fam_time_s=120*t,cy5_time_s=120*t+20,
                             condensate_count_2d=0 if empty else 1,
                             condensate_area_fraction=0 if empty else .1,
                             fam_condensate_signal_fraction=None if empty else .2,
                             fam_top5_signal_fraction=None if empty else .1,
                             fam_dense_dilute_ratio_bgcorrected=None if empty else 2.,
                             condensate_diameter_median_um=None if empty else 2.,
                             condensate_diameter_q25_um=None if empty else 2.,
                             condensate_diameter_q75_um=None if empty else 2.,
                             cy5_whole_mean=100.,cy5_whole_mean_bgcorrected=None if empty else 90.,
                             qc='insufficient_background' if empty else '',circle_center_qc=''))
            if not empty:
                objects.append(dict(position=0,z_index=3,droplet_id=did,time_index=t,apparent_diameter_um=2.))
    pd.DataFrame(rows).to_csv(tmp_path/'droplets.csv',index=False)
    pd.DataFrame(objects).to_csv(tmp_path/'condensates.csv',index=False)
    original=(tmp_path/'droplets.csv').read_bytes()
    out=make_plots(tmp_path)
    result=json.loads((out/'report.json').read_text())
    assert result['status']=='complete' and result['plots']==3
    assert len(list(out.glob('*.png')))==3
    assert (tmp_path/'droplets.csv').read_bytes()==original
    hist=pd.read_csv(out/'size_histograms.csv')
    empty=hist[hist.droplet_id==2]
    assert empty['count'].eq(0).all()
    assert empty.fraction_of_detected_condensates.isna().all()
    assert hist[hist.droplet_id==3]['count'].sum()==2
    assert not list(out.glob('plot_tables_*'))
