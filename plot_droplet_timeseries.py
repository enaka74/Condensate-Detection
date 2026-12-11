"""Plot per-droplet time series and size histograms without reopening ND2.

CSV import is chunked into a temporary on-disk SQLite database. Only one
water droplet's measurement rows and one chunk of object sizes are in memory.
"""
import argparse
import csv
import html
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd


PLOT_NUMERIC_COLUMNS = (
    'fam_time_s', 'cy5_time_s', 'condensate_count_2d', 'condensate_area_fraction',
    'fam_condensate_signal_fraction', 'fam_top5_signal_fraction',
    'fam_dense_dilute_ratio_bgcorrected', 'condensate_diameter_median_um',
    'condensate_diameter_q25_um', 'condensate_diameter_q75_um',
    'cy5_whole_mean', 'cy5_whole_mean_bgcorrected',
)


def import_csv(db, path, table):
    first = True
    for chunk in pd.read_csv(path, chunksize=10000):
        chunk.to_sql(table, db, if_exists='replace' if first else 'append', index=False)
        first = False
    db.execute(f'CREATE INDEX {table}_key ON {table}(position,z_index,droplet_id,time_index)')


def size_histogram(db, key, time_index, bins):
    counts = np.zeros(len(bins)-1, dtype=np.int64)
    n = 0
    for chunk in pd.read_sql_query('SELECT apparent_diameter_um FROM objects WHERE position=? AND z_index=? AND droplet_id=? AND time_index=?',
                                  db, params=(*key,int(time_index)), chunksize=10000):
        values = chunk.apparent_diameter_um.to_numpy()
        counts += np.histogram(values, bins=bins)[0]
        n += len(values)
    if counts.sum() != n:
        raise ValueError('Object diameters outside histogram range; check run config and CSV')
    return counts


def make_plots(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from datetime import datetime
    import uuid
    directory = Path(directory)
    run = json.loads((directory/'run.json').read_text())
    if run['status'] != 'complete':
        raise ValueError('Analysis is incomplete; inspect run.json before plotting')
    report = directory/('plots_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    report.mkdir()
    status = dict(status='running', source_analysis_sha256=run.get('analysis_sha256'), plots=0)
    (report/'report.json').write_text(json.dumps(status, indent=2))
    bins = np.linspace(0, run['config']['spot_max_diameter_um'], 33)
    try:
        with tempfile.TemporaryDirectory(prefix='plot_tables_', dir=report) as temporary:
            with sqlite3.connect(str(Path(temporary)/'tables.sqlite')) as db:
                db.execute('PRAGMA cache_size=-8192')  # 8 MiB SQLite page cache
                db.execute('PRAGMA temp_store=FILE')
                import_csv(db, directory/'droplets.csv', 'droplets')
                import_csv(db, directory/'condensates.csv', 'objects')
                columns = {r[1] for r in db.execute('PRAGMA table_info(droplets)')}
                required = {'fam_condensate_signal_fraction','fam_top5_signal_fraction','condensate_diameter_median_um'}
                if not required <= columns:
                    raise ValueError('Older measurement CSV: rerun analysis with current code to calculate localization metrics')
                with open(report/'size_histograms.csv','w',newline='') as hf, open(report/'index.html','w') as index:
                    writer = csv.writer(hf)
                    writer.writerow(['position','z_index','droplet_id','time_index','fam_time_s','diameter_bin_left_um','diameter_bin_right_um','count','fraction_of_detected_condensates'])
                    index.write('<!doctype html><meta charset="utf-8"><title>Droplet time series</title><h1>ドロップレット別時系列</h1><p>固定ROI・2D断面の測定です。Z間の個数は合算しません。各PNGの左上から個数、面積割合、FAM集中率、コントラスト、サイズ、Cy5、サイズ分布、QCを表示します。検出なしのサイズは欠測です。</p><p>FAM集中率は負の背景補正値を0とした内部蛍光から計算します。上位5%割合は一様なら5%です。直線は測定点の接続であり、その間の実測値ではありません。</p><ul>')
                    keys = db.execute('SELECT DISTINCT position,z_index,droplet_id FROM droplets ORDER BY position,z_index,droplet_id')
                    for key in keys:
                        g = pd.read_sql_query('SELECT * FROM droplets WHERE position=? AND z_index=? AND droplet_id=? ORDER BY time_index', db, params=key)
                        # SQL NULL-only columns become object/None after selecting
                        # an individual droplet, even when the source CSV is numeric.
                        # Preserve missing values as float NaN for every plot; never
                        # substitute zero sizes or silently coerce invalid text.
                        for column in PLOT_NUMERIC_COLUMNS:
                            g[column] = pd.to_numeric(g[column], errors='raise').to_numpy(dtype=np.float64, na_value=np.nan)
                        t0 = db.execute('SELECT MIN(fam_time_s) FROM droplets WHERE position=? AND z_index=?',key[:2]).fetchone()[0]
                        t = (g.fam_time_s.to_numpy()-t0)/60
                        tc = (g.cy5_time_s.to_numpy()-t0)/60
                        h = np.zeros((len(bins)-1,len(g)),dtype=np.int64)
                        for k,row in enumerate(g.itertuples()):
                            h[:,k] = size_histogram(db, key, row.time_index, bins)
                            if h[:,k].sum() != row.condensate_count_2d:
                                raise ValueError('Droplet counts do not match object CSV')
                            total = h[:,k].sum()
                            for j,count in enumerate(h[:,k]):
                                writer.writerow([*key,row.time_index,row.fam_time_s,bins[j],bins[j+1],int(count),count/total if total else np.nan])
                        fig, axs = plt.subplots(2,4,figsize=(16,8))
                        a = axs.ravel()
                        a[0].plot(t,g.condensate_count_2d,'o-'); a[0].set_title('Condensate count (2D)')
                        a[1].plot(t,100*g.condensate_area_fraction,'o-'); a[1].set_title('Condensate area / interior (%)')
                        a[2].plot(t,100*g.fam_condensate_signal_fraction,'o-',label='Detected condensates')
                        a[2].plot(t,100*g.fam_top5_signal_fraction,'s-',label='Brightest 5% of pixels')
                        a[2].axhline(5,ls=':',color='gray',lw=.8); a[2].set_title('FAM signal fraction (%)'); a[2].legend(fontsize=7)
                        a[3].plot(t,g.fam_dense_dilute_ratio_bgcorrected,'o-'); a[3].set_title('FAM dense / dilute (bg corrected)')
                        a[4].plot(t,g.condensate_diameter_median_um,'o-',label='Median')
                        a[4].fill_between(t,g.condensate_diameter_q25_um.to_numpy(dtype=float),
                                          g.condensate_diameter_q75_um.to_numpy(dtype=float),alpha=.2,label='25–75%')
                        a[4].set_title('Apparent diameter (µm)'); a[4].legend(fontsize=7)
                        if not np.isfinite(g.condensate_diameter_median_um).any():
                            message = 'No detected condensates' if g.condensate_count_2d.eq(0).all() else 'No valid size measurements'
                            a[4].text(.5,.5,message,ha='center',va='center',transform=a[4].transAxes,fontsize=8)
                        a[5].plot(tc,g.cy5_whole_mean,'o-',label='Raw')
                        a[5].plot(tc,g.cy5_whole_mean_bgcorrected,'s-',label='Background corrected')
                        a[5].set_title('Cy5 mean intensity'); a[5].legend(fontsize=7)
                        totals = h.sum(axis=0)
                        fractions = np.divide(h,totals[None,:],out=np.full(h.shape,np.nan),where=totals[None,:]>0)
                        im = a[6].imshow(fractions, origin='lower', aspect='auto', extent=(-.5,len(g)-.5,bins[0],bins[-1]),vmin=0,vmax=1,cmap='viridis')
                        fig.colorbar(im,ax=a[6],fraction=.04,pad=.02,label='Fraction')
                        a[6].set_xticks(np.arange(len(g)),[f'{x:.1f}' for x in t],rotation=60,fontsize=7)
                        a[6].set_title('Diameter distribution (fraction 0–1)')
                        a[6].set_ylabel('Apparent diameter (µm)'); a[6].set_xlabel('Sampled times (min; equal column widths)')
                        flags = sorted({flag for col in ('qc','circle_center_qc') for value in g[col].dropna().astype(str) for flag in value.split(';') if flag})
                        text = f'XY {key[0]}, Z {key[1]}, droplet {key[2]}\n{len(g)} measured timepoints\nFixed circle; no motion correction\n\nQC: '+('\n'.join(flags) if flags else 'none')
                        a[7].text(0,1,text,va='top',fontsize=9,wrap=True); a[7].axis('off')
                        for ax in a[:6]:
                            ax.set_xlabel('Minutes from first FAM frame'); ax.grid(alpha=.2)
                            left, right = min(t.min(),tc.min()), max(t.max(),tc.max())
                            pad = max((right-left)*.03,.1)
                            ax.set_xlim(left-pad,right+pad)
                        fig.suptitle(f'XY {key[0]} / Z {key[1]} / droplet {key[2]} — inspect overlays for drift and segmentation')
                        fig.tight_layout()
                        name = f'p{key[0]:03d}_z{key[1]:03d}_droplet{key[2]:05d}.png'
                        fig.savefig(report/name,dpi=120); plt.close(fig)
                        index.write(f'<li><a href="{html.escape(name)}">XY {key[0]} / Z {key[1]} / Droplet {key[2]}</a></li>\n')
                        status['plots'] += 1
                        if status['plots'] % 20 == 0:
                            print(f'Plotted {status["plots"]} droplets',flush=True)
                    index.write('</ul>')
        status['status'] = 'complete'
    except Exception as exc:
        status.update(status='failed',error=str(exc))
        raise
    finally:
        (report/'report.json').write_text(json.dumps(status,indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_directory', type=Path)
    print(make_plots(parser.parse_args().result_directory))
