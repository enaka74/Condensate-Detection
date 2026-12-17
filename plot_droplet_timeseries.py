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
from time import perf_counter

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
    for chunk in pd.read_csv(path, chunksize=10000, dtype={'sample_id':str}):
        if 'track_z_index' not in chunk:
            chunk['track_z_index'] = chunk.z_index
        if 'sample_id' not in chunk:
            chunk['sample_id'] = 'XY_'+chunk.position.astype(str)
        chunk.to_sql(table, db, if_exists='replace' if first else 'append', index=False)
        first = False
    db.execute(f'CREATE INDEX {table}_key ON {table}(position,track_z_index,droplet_id,time_index)')


def size_histogram(db, key, time_index, bins):
    counts = np.zeros(len(bins)-1, dtype=np.int64)
    n = 0
    for chunk in pd.read_sql_query('SELECT apparent_diameter_um FROM objects WHERE position=? AND track_z_index=? AND droplet_id=? AND time_index=?',
                                  db, params=(*key,int(time_index)), chunksize=10000):
        values = chunk.apparent_diameter_um.to_numpy()
        counts += np.histogram(values, bins=bins)[0]
        n += len(values)
    if counts.sum() != n:
        raise ValueError('Object diameters outside histogram range; check run config and CSV')
    return counts


SUMMARY_METRICS = {
    'condensate_count_2d':'Count per droplet (2D)',
    'fam_condensate_signal_fraction':'FAM condensate signal fraction',
    'fam_top5_signal_fraction':'FAM brightest 5% signal fraction',
    'fam_dense_dilute_ratio_bgcorrected':'FAM dense / dilute',
    'condensate_diameter_median_um':'Mean of droplet median diameters (µm)',
    'cy5_whole_mean_bgcorrected':'Cy5 mean (background corrected)',
}


def sample_summary(db, report, plt):
    """Average droplets within XY, then average XY equally within sample.

XY fields are technical subsamples, not independent biological replicates.
Fixed-Z runs keep each reference Z separate; never sum counts across Z.
"""
    out = report/'sample_summary'
    out.mkdir()
    aggregates = ','.join(f'AVG({m}) AS {m}, COUNT({m}) AS n_valid_{m}' for m in SUMMARY_METRICS)
    db.execute('CREATE TABLE origins AS SELECT position,track_z_index,MIN(fam_time_s) AS t0 FROM droplets GROUP BY position,track_z_index')
    db.execute(f'''CREATE TABLE xy_summary AS
        SELECT sample_id,d.position,d.track_z_index,time_index,COUNT(*) AS n_droplets,
        AVG((fam_time_s-o.t0)/60.) AS fam_elapsed_min,
        AVG((cy5_time_s-o.t0)/60.) AS cy5_elapsed_min,{aggregates}
        FROM droplets d JOIN origins o ON d.position=o.position AND d.track_z_index=o.track_z_index
        GROUP BY sample_id,d.position,d.track_z_index,time_index''')
    ag = ','.join(f'AVG({m}) AS {m}, MIN({m}) AS min_xy_{m}, MAX({m}) AS max_xy_{m}, COUNT({m}) AS n_xy_{m}' for m in SUMMARY_METRICS)
    db.execute(f'''CREATE TABLE sample_summary AS
        SELECT sample_id,track_z_index,time_index,COUNT(*) AS n_xy,SUM(n_droplets) AS n_droplets,
        AVG(fam_elapsed_min) AS fam_elapsed_min,AVG(cy5_elapsed_min) AS cy5_elapsed_min,{ag}
        FROM xy_summary GROUP BY sample_id,track_z_index,time_index''')
    for table in ('xy_summary','sample_summary'):
        cursor = db.execute(f'SELECT * FROM {table} ORDER BY sample_id,track_z_index,time_index')
        with open(out/f'{table}.csv','w',newline='') as f:
            w = csv.writer(f)
            w.writerow([d[0] for d in cursor.description])
            w.writerows(cursor)
    with open(out/'index.html','w') as index:
        index.write('<!doctype html><meta charset="utf-8"><h1>Sample summaries</h1><p>Mean within each XY, then equal-weight mean across XY. Shading: minimum–maximum XY means, not a confidence interval. XY fields are technical subsamples, not biological replicates. Missing values are omitted per metric; inspect valid counts in CSV. Times are mean acquisition offsets from each XY reference origin.</p><ul>')
        for i,(sample,z) in enumerate(db.execute('SELECT DISTINCT sample_id,track_z_index FROM sample_summary ORDER BY sample_id,track_z_index')):
            g = pd.read_sql_query('SELECT * FROM sample_summary WHERE sample_id=? AND track_z_index=? ORDER BY time_index',db,params=(sample,z))
            fig, axes = plt.subplots(2,3,figsize=(14,8))
            for ax,(metric,label) in zip(axes.ravel(),SUMMARY_METRICS.items()):
                def numeric(name):
                    return pd.to_numeric(g[name],errors='raise').to_numpy(dtype=float,na_value=np.nan)
                t = numeric('cy5_elapsed_min' if metric.startswith('cy5') else 'fam_elapsed_min')
                ax.plot(t,numeric(metric),'o-',label='Equal-weight XY mean')
                ax.fill_between(t,numeric('min_xy_'+metric),numeric('max_xy_'+metric),alpha=.2,label='XY range')
                ax.set_title(label); ax.set_xlabel('Elapsed minutes'); ax.grid(alpha=.2)
            fig.suptitle(f'{sample} / reference Z {z} / {int(g.n_xy.max())} XY fields (technical subsamples)')
            axes.ravel()[0].legend(fontsize=8)
            fig.tight_layout()
            name = f'sample_{i:03d}.png'
            fig.savefig(out/name,dpi=120); plt.close(fig)
            index.write(f'<li><a href="{name}">{html.escape(str(sample))} / reference Z {z}</a></li>')
        index.write('</ul>')


def make_plots(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from datetime import datetime
    import uuid
    started = perf_counter()
    directory = Path(directory)
    run = json.loads((directory/'run.json').read_text())
    if run['status'] != 'complete':
        raise ValueError('Analysis is incomplete; inspect run.json before plotting')
    report = directory/('plots_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    report.mkdir()
    status = dict(status='running', source_analysis_sha256=run.get('analysis_sha256'), plots=0)
    (report/'report.json').write_text(json.dumps(status, indent=2))
    bins = np.linspace(0, run['config']['spot_max_diameter_um'], 33)
    auto = run.get('measurement_mode') == 'focus_selected_2d'
    moving = run.get('mask_mode') == 'tracked_centers_fixed_radii'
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
                    writer.writerow(['sample_id','position','track_z_index','z_index','droplet_id','time_index','fam_time_s','diameter_bin_left_um','diameter_bin_right_um','count','fraction_of_detected_condensates'])
                    index.write('<!doctype html><meta charset="utf-8"><title>Droplet time series</title><h1>ドロップレット別時系列</h1><p>半径を固定した円形ROIによる2D断面の測定です。追跡モードでは中心が移動します。Z間の個数は合算しません。各PNGに個数、面積割合、FAM集中率、コントラスト、サイズ、Cy5、サイズ分布、QCを表示し、モードに応じて選択Zや変位を追加します。検出なしのサイズは欠測です。</p><p>FAM集中率は負の背景補正値を0とした内部蛍光から計算します。上位5%割合は一様なら5%です。直線は測定点の接続であり、その間の実測値ではありません。</p><ul>')
                    if auto:
                        index.write('</ul><p>Focus selection: IDs and circle radii stay fixed while measured Z may change. Inspect the selected-Z plot and QC. Focus scores require visual validation. These are apparent 2D measurements.</p><ul>')
                    if moving:
                        index.write('</ul><p>Cy5 position tracking: masks move with each droplet. Orange dashed circles in overlays are unreliable and are not quantified. Missing tracking measurements remain NaN, including counts and histogram counts; zero means a valid measurement with no detected condensates.</p><ul>')
                    keys = db.execute('SELECT DISTINCT position,track_z_index,droplet_id FROM droplets ORDER BY position,track_z_index,droplet_id')
                    for key in keys:
                        g = pd.read_sql_query('SELECT * FROM droplets WHERE position=? AND track_z_index=? AND droplet_id=? ORDER BY time_index', db, params=key)
                        if g.time_index.duplicated().any():
                            raise ValueError('Duplicate timepoints for one droplet identity')
                        # SQL NULL-only columns become object/None after selecting
                        # an individual droplet, even when the source CSV is numeric.
                        # Preserve missing values as float NaN for every plot; never
                        # substitute zero sizes or silently coerce invalid text.
                        for column in PLOT_NUMERIC_COLUMNS:
                            g[column] = pd.to_numeric(g[column], errors='raise').to_numpy(dtype=np.float64, na_value=np.nan)
                        t0 = db.execute('SELECT MIN(fam_time_s) FROM droplets WHERE position=? AND track_z_index=?',key[:2]).fetchone()[0]
                        t = (g.fam_time_s.to_numpy()-t0)/60
                        tc = (g.cy5_time_s.to_numpy()-t0)/60
                        h = np.zeros((len(bins)-1,len(g)),dtype=float)
                        for k,row in enumerate(g.itertuples()):
                            h[:,k] = size_histogram(db, key, row.time_index, bins)
                            if not np.isfinite(row.condensate_count_2d):
                                if h[:,k].sum() != 0:
                                    raise ValueError('Missing measurement has object rows')
                                h[:,k] = np.nan
                            elif h[:,k].sum() != row.condensate_count_2d:
                                raise ValueError('Droplet counts do not match object CSV')
                            total = h[:,k].sum()
                            for j,count in enumerate(h[:,k]):
                                writer.writerow([row.sample_id,key[0],key[1],row.z_index,key[2],row.time_index,row.fam_time_s,bins[j],bins[j+1],int(count) if np.isfinite(count) else np.nan,count/total if total > 0 else np.nan])
                        if moving:
                            fig,axs = plt.subplots(3,4,figsize=(18,12))
                        else:
                            fig, axs = plt.subplots(3,3,figsize=(16,11)) if auto else plt.subplots(2,4,figsize=(16,8))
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
                        flags = sorted({flag for col in ('qc','circle_center_qc','focus_qc','tracking_qc') if col in g for value in g[col].dropna().astype(str) for flag in value.split(';') if flag})
                        mode = 'Fixed radius; Cy5 center tracking' if moving else 'Fixed circle; no motion correction'
                        text = f'{g.sample_id.iloc[0]} / XY {key[0]}, reference Z {key[1]}, droplet {key[2]}\n{g.condensate_count_2d.notna().sum()}/{len(g)} valid measurements\n{mode}\n\nQC: '+('\n'.join(flags) if flags else 'none')
                        qc_axis = a[11] if moving else (a[8] if auto else a[7])
                        qc_axis.text(0,1,text,va='top',fontsize=8,wrap=True); qc_axis.axis('off')
                        if auto or moving:
                            a[7].step(t,g.z_index,where='mid',label='Selected Z')
                            a[7].plot(t,g.z_index,'o'); a[7].set_title('Selected Z (zero-based)')
                            a[7].set_yticks(run.get('z_indices',sorted(g.z_index.unique())))
                            a[7].set_xlabel('Minutes from first FAM frame'); a[7].grid(alpha=.2)
                            weak = g.focus_qc.fillna('').str.contains('ambiguous|uninformative|insufficient')
                            a[7].scatter(t[weak],g.z_index[weak],color='red',marker='x',s=70,label='Uncertain')
                            a[7].legend(fontsize=7)
                        if moving:
                            ok = pd.to_numeric(g.tracking_valid).eq(1).to_numpy()
                            for axis,column,label in ((a[8],'shift_x_px','X displacement (µm)'),(a[9],'shift_y_px','Y displacement (µm)')):
                                values = pd.to_numeric(g[column]).to_numpy(dtype=float,na_value=np.nan)*run['pixel_size_um']
                                axis.plot(t,np.where(ok,values,np.nan),'o-')
                                axis.set_title(label); axis.set_xlabel('Elapsed minutes'); axis.grid(alpha=.2)
                            a[10].plot(t,pd.to_numeric(g.tracking_correlation).to_numpy(dtype=float,na_value=np.nan),'o-')
                            a[10].axhline(run['config']['tracking_min_correlation'],ls=':',color='gray')
                            a[10].set_title('Cy5 pattern correlation (not a probability)')
                            a[10].set_xlabel('Elapsed minutes'); a[10].grid(alpha=.2)
                        for ax in a[:6]:
                            ax.set_xlabel('Minutes from first FAM frame'); ax.grid(alpha=.2)
                            left, right = min(t.min(),tc.min()), max(t.max(),tc.max())
                            pad = max((right-left)*.03,.1)
                            ax.set_xlim(left-pad,right+pad)
                        fig.suptitle(f'{g.sample_id.iloc[0]} / XY {key[0]} / reference Z {key[1]} / droplet {key[2]} — inspect overlays for drift and segmentation')
                        fig.tight_layout()
                        name = f'p{key[0]:03d}_z{key[1]:03d}_droplet{key[2]:05d}.png'
                        fig.savefig(report/name,dpi=120); plt.close(fig)
                        index.write(f'<li><a href="{html.escape(name)}">{html.escape(str(g.sample_id.iloc[0]))} / XY {key[0]} / reference Z {key[1]} / Droplet {key[2]}</a></li>\n')
                        status['plots'] += 1
                        if status['plots'] % 20 == 0:
                            print(f'Plotted {status["plots"]} droplets',flush=True)
                    index.write('</ul><p><a href="sample_summary/index.html">Sample summaries</a></p>')
                sample_summary(db, report, plt)
        status['status'] = 'complete'
    except Exception as exc:
        status.update(status='failed',error=str(exc))
        raise
    finally:
        status['plotting_s'] = perf_counter()-started
        (report/'report.json').write_text(json.dumps(status,indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_directory', type=Path)
    print(make_plots(parser.parse_args().result_directory))
