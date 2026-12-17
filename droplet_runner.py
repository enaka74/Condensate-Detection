"""Streaming acquisition orchestration, including BF autofocus and sample metadata."""
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter
import uuid

import numpy as np

import droplet_analysis as da
from droplet_focus import focus_regions, score_brightfield, select_focus


class Timer:
    phases = ('read_s', 'reference_s', 'focus_s', 'quantify_s', 'output_s')

    def __init__(self):
        self.started = perf_counter()
        self.values = dict.fromkeys(self.phases, 0.)
        self.values['frame_reads'] = 0

    @contextmanager
    def measure(self, phase):
        start = perf_counter()
        try:
            yield
        finally:
            self.values[phase] += perf_counter()-start

    def read(self, f, i):
        with self.measure('read_s'):
            frame = da.read_plane(f, i)
        self.values['frame_reads'] += 1
        return frame


def make_reference(frame, channels, source, px, cfg, out, p, z, t, sample, audit):
    fam_i, cy5_i, boundary_i = channels
    boundary, cy5 = frame[boundary_i], frame[cy5_i]
    detected = da.detect_droplets(boundary, px, cfg, source)
    if cfg.circle_center_source == 'cy5':
        center_labels = da.detect_droplets(cy5, px, cfg, 'fam')
        circles = da.fit_channel_circles(detected, center_labels,
                    cfg.droplet_max_diameter_um/px/2, cfg.center_match_min_iou,
                    cy5_image=cy5, px=px, cfg=cfg)
    else:
        center_labels = detected
        circles = da.fit_circles(detected, cfg.droplet_max_diameter_um/px/2)
    circles = da.resolve_circle_overlaps(circles)
    labels = da.rasterize_circles(circles, detected.shape)
    exclusion = (detected > 0) | (center_labels > 0)
    geometry = {c.droplet_id: dict(circle_center_y_px=c.center_y_px,
                circle_center_x_px=c.center_x_px, circle_fitted_radius_um=c.fitted_radius_px*px,
                circle_radius_um=c.radius_px*px, circle_radius_scale=c.radius_scale,
                circle_center_qc=c.center_qc) for c in circles if not c.excluded}
    audit.write([dict(sample_id=sample, position=p, z_index=z, reference_time_index=t,
                     **asdict(c), final_radius_px=c.radius_px if not c.excluded else np.nan,
                     final_radius_um=c.radius_px*px if not c.excluded else np.nan) for c in circles])
    stem = f'p{p:03d}_z{z:03d}'
    np.savez_compressed(out/'masks'/f'{stem}_reference.npz', labels=labels,
                        detected_labels=detected, center_labels=center_labels)
    da.save_circle_qc(boundary, detected, circles, out/'circle_qc'/f'{stem}.png')
    da.save_center_qc(cy5, circles, out/'center_qc'/f'{stem}.png')
    return labels, exclusion, geometry, circles


def run(path, output_root, cfg=None):
    import nd2
    cfg = cfg or da.Config()
    cfg.validate()
    timer = Timer()
    path, output_root = Path(path), Path(output_root)
    out = output_root/(path.stem.replace(' ', '_')+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    for folder in ('overlays', 'masks', 'circle_qc', 'center_qc'):
        (out/folder).mkdir()
    metadata = da.inspect_nd2(path)
    hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ('droplet_analysis.py', 'droplet_runner.py', 'droplet_focus.py')}
    auto = cfg.focus_mode != 'fixed'
    manifest = dict(input_name=path.name, input_size_bytes=path.stat().st_size,
                    config=asdict(cfg), source_sha256=hashes,
                    analysis_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                    metadata=metadata, status='running',
                    measurement_mode='focus_selected_2d' if auto else 'independent_2d_planes',
                    mask_mode='fixed_fitted_circles', overlap_max_radius_shrink=.10,
                    versions={p: importlib.metadata.version(p) for p in ('nd2','numpy','scipy','scikit-image')})
    manifest_path = out/'run.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    writers = []
    def writer(name, fields):
        obj = da.CSVWriter(out/name, fields)
        writers.append(obj)
        return obj
    try:
        with nd2.ND2File(path) as f:
            names = metadata['channels']
            fam_i = da.resolve_channel(names, cfg.fam_channel, 'fam')
            cy5_i = da.resolve_channel(names, cfg.cy5_channel, 'cy5')
            bf_i = da.resolve_channel(names, cfg.bf_channel, 'bf', optional=True)
            if fam_i == cy5_i or bf_i in (fam_i, cy5_i):
                raise ValueError('FAM, Cy5 and BF must be distinct channels')
            if auto and bf_i is None:
                raise ValueError('BF autofocus requires a Bright field channel. Set bf_channel or --bf-channel; use focus_mode=fixed for files without BF.')
            source = ('bf' if bf_i is not None else 'fam') if cfg.boundary_source == 'auto' else cfg.boundary_source
            if source == 'bf' and bf_i is None:
                raise ValueError('BF requested but no BF channel found')
            boundary_i = bf_i if source == 'bf' else fam_i
            px = cfg.pixel_size_um or metadata['voxel_um']['x']
            if not np.isfinite(px) or px <= 0:
                raise ValueError('Missing spatial calibration; set pixel_size_um')
            if cfg.pixel_size_um is None and not np.isclose(px, metadata['voxel_um']['y']):
                raise ValueError('Anisotropic XY pixels are not supported')
            mapping = da.frame_map(f.loop_indices)
            available_p = sorted({p for p,z,t in mapping})
            available_z = sorted({z for p,z,t in mapping})
            ps = available_p if cfg.positions is None else cfg.positions
            zs = sorted(available_z if cfg.z_indices is None else cfg.z_indices)
            if set(ps)-set(available_p) or set(zs)-set(available_z):
                raise ValueError('Requested position/Z indices do not exist')
            if cfg.position_samples and (set(map(str, ps))-cfg.position_samples.keys()
                                        or set(map(int, cfg.position_samples))-set(available_p)):
                raise ValueError('position_samples must cover every selected XY and contain only existing XY positions')
            samples = {p: cfg.position_samples.get(str(p), f'XY_{p}') for p in ps}
            ref_z = cfg.focus_reference_z if cfg.focus_reference_z is not None else zs[len(zs)//2]
            if auto and ref_z not in zs:
                raise ValueError('focus_reference_z must be in the candidate Z indices')
            manifest.update(channels=dict(fam=fam_i, cy5=cy5_i, bf=bf_i), boundary_source=source,
                circle_center_source=cfg.circle_center_source,
                circle_center_method=cfg.circle_center_method if cfg.circle_center_source == 'cy5' else 'contour',
                pixel_size_um=px, positions=ps, z_indices=zs, position_samples=samples,
                focus_reference_z=ref_z if auto else None,
                time_note='Per-channel ND2 times; equal timestamps may not resolve sequential channel delays.',
                focus_note='BF boundary sharpness is heuristic. Fixed XY masks; selected Z can change. Counts and sizes remain apparent 2D measurements.' if auto else '')
            manifest_path.write_text(json.dumps(manifest, indent=2))
            dummy = np.ones((20,20), np.uint16)
            dr, _, _ = da.quantify(dummy, dummy, dummy.astype(np.int32), px, cfg)
            spot_fields = ['droplet_id','condensate_id','centroid_y_px','centroid_x_px',
                'apparent_area_um2','apparent_diameter_um','fam_mean','cy5_mean','fam_dilute_mean',
                'fam_excess','fam_dense_dilute_ratio_bgcorrected','qc']
            context_fields = ['sample_id','position','track_z_index','z_index','time_index','frame_index',
                'fam_time_s','cy5_time_s','bf_time_s','channel_delta_s','stage_z_um','shift_y_px','shift_x_px','frame_qc']
            focus_fields = ['focus_mode','focus_score','focus_best_z_index','focus_best_score','focus_confidence','focus_qc']
            geometry_fields = ['circle_center_y_px','circle_center_x_px','circle_fitted_radius_um',
                               'circle_radius_um','circle_radius_scale','circle_center_qc']
            droplets = writer('droplets.csv', context_fields+list(dr[0])+geometry_fields+focus_fields)
            objects = writer('condensates.csv', context_fields+spot_fields+focus_fields)
            frames = writer('frames.csv', context_fields+['droplet_count','status'])
            audit = writer('circles.csv', ['sample_id','position','z_index','reference_time_index']+
                           list(asdict(da.Circle(1,0,0,1)))+['final_radius_px','final_radius_um'])
            focus_context = ['sample_id','position','track_z_index','time_index','droplet_id']
            selections = writer('focus_selection.csv', focus_context+['z_index','previous_z_index']+focus_fields)
            scores_file = writer('focus_scores.csv', focus_context+['z_index','bf_time_s','bf_score','scope_score','selected'])
            timing_file = writer('timings.csv', ['sample_id','position','track_z_index','time_index',
                'candidate_z_count','selected_z_count','droplet_count','frame_reads',*Timer.phases,'total_s'])
            bits = f.attributes.bitsPerComponentSignificant
            saturation = 2**bits-1 if np.issubdtype(f.dtype, np.integer) else np.inf
            for p in ps:
                sample = samples[p]
                for anchor in ([ref_z] if auto else zs):
                    ts = sorted({t for pp,z,t in mapping if pp == p and (z in zs if auto else z == anchor)})
                    if cfg.max_timepoints:
                        ts = ts[:cfg.max_timepoints]
                    labels, previous = None, {}
                    for ti, t in enumerate(ts):
                        started, before = perf_counter(), timer.values.copy()
                        if not auto or labels is None:
                            if (p,anchor,t) not in mapping:
                                raise ValueError(f'Reference Z={anchor} missing at initial time T={t}, XY={p}')
                            frame = timer.read(f, mapping[p,anchor,t])
                        if labels is None:
                            with timer.measure('reference_s'):
                                labels, exclusion, geometry, circles = make_reference(frame,
                                    (fam_i,cy5_i,boundary_i), source, px, cfg, out, p, anchor, t, sample, audit)
                                regions = focus_regions(circles, labels, px, cfg) if auto else []
                            ids = list(geometry)
                            if auto:
                                del frame
                        available = [z for z in zs if (p,z,t) in mapping] if auto else [anchor]
                        if auto:
                            matrix = np.full((len(ids),len(available)), np.nan)
                            bf_times = []
                            for j,z in enumerate(available):
                                frame = timer.read(f, mapping[p,z,t])
                                with timer.measure('focus_s'):
                                    matrix[:,j] = score_brightfield(frame[bf_i], regions, px, cfg)
                                bf_times.append(float(f.frame_metadata(mapping[p,z,t]).channels[bf_i].time.relativeTimeMs)/1000)
                                del frame
                            with timer.measure('focus_s'):
                                choices, scope = select_focus(available, matrix, ids, previous, anchor, cfg)
                                for did, choice in choices.items():
                                    choice['focus_mode'] = cfg.focus_mode
                                    if len(available) < len(zs):
                                        choice['focus_qc'] = ';'.join(filter(None, (choice['focus_qc'],'focus_missing_z')))
                                    previous[did] = choice['z_index']
                            with timer.measure('output_s'):
                                for i,did in enumerate(ids):
                                    fc = dict(sample_id=sample, position=p, track_z_index=anchor, time_index=t, droplet_id=did)
                                    selections.write([{**fc, **choices[did]}])
                                    scores_file.write([{**fc, 'z_index':z, 'bf_time_s':bf_times[j],
                                        'bf_score':matrix[i,j], 'scope_score':scope[j] if cfg.focus_mode == 'frame' else matrix[i,j],
                                        'selected':int(z == choices[did]['z_index'])} for j,z in enumerate(available)])
                            groups = {z:{did for did in ids if choices[did]['z_index'] == z}
                                      for z in sorted({c['z_index'] for c in choices.values()})}
                            if not groups:
                                # Emit an explicit no_droplets frame and overlay
                                # instead of silently producing no frame records.
                                groups = {anchor if anchor in available else available[0]:set()}
                        else:
                            groups = {anchor:set(ids)}
                            choices = {did:dict(focus_mode='fixed', focus_score=np.nan,
                                focus_best_z_index=anchor, focus_best_score=np.nan,
                                focus_confidence=np.nan, focus_qc='') for did in ids}
                        count = 0
                        for z, selected_ids in groups.items():
                            fi = mapping[p,z,t]
                            if auto:
                                frame = timer.read(f, fi)
                            md = f.frame_metadata(fi).channels
                            tf, tc = (float(md[i].time.relativeTimeMs)/1000 for i in (fam_i,cy5_i))
                            context = dict(sample_id=sample, position=p, track_z_index=anchor, z_index=z,
                                time_index=t, frame_index=fi, fam_time_s=tf, cy5_time_s=tc, channel_delta_s=tc-tf,
                                bf_time_s=float(md[bf_i].time.relativeTimeMs)/1000 if bf_i is not None else np.nan,
                                stage_z_um=md[fam_i].position.stagePositionUm.z, shift_y_px=0., shift_x_px=0.,
                                frame_qc='fixed_circle_mask;variable_z' if auto else 'fixed_circle_mask')
                            with timer.measure('quantify_s'):
                                rows, spot_rows, spot_img = da.quantify(frame[fam_i], frame[cy5_i], labels,
                                    px, cfg, saturation, exclusion, selected_ids)
                            def focused(row):
                                return {key:choices[row['droplet_id']][key] for key in focus_fields}
                            with timer.measure('output_s'):
                                droplets.write([{**context, **r, **geometry[r['droplet_id']], **focused(r)} for r in rows])
                                objects.write([{**context, **r, **focused(r)} for r in spot_rows])
                                frames.write([{**context, 'droplet_count':len(rows), 'status':'ok' if rows else 'no_droplets'}])
                                if ti % cfg.overlay_every == 0:
                                    display_labels = np.where(np.isin(labels, list(selected_ids)), labels, 0) if auto else labels
                                    stem = f'p{p:03d}_z{z:03d}_t{t:05d}'
                                    da.save_overlay(frame[fam_i], frame[cy5_i], display_labels, spot_img,
                                        out/'overlays'/f'{stem}.png', f'{sample}: P={p}, Z={z}, T={t}',
                                        frame[bf_i] if auto else None)
                                    np.savez_compressed(out/'masks'/f'{stem}_spots.npz',
                                        droplet_labels=labels, condensate_labels=spot_img,
                                        measured_droplet_ids=np.array(sorted(selected_ids), dtype=np.int32))
                                    del display_labels
                            count += len(spot_rows)
                            del frame, spot_img
                        timing = {k:timer.values[k]-before[k] for k in timer.values}
                        elapsed = perf_counter()-started
                        timing_file.write([dict(sample_id=sample, position=p, track_z_index=anchor,
                            time_index=t, candidate_z_count=len(available), selected_z_count=len(groups),
                            droplet_count=len(ids), **timing, total_s=elapsed)])
                        print(f'{sample} P{p} T{t}: {len(ids)} droplets, {count} candidate condensates; '
                              f'Z={list(groups)}, reads={timing["frame_reads"]}, {elapsed:.1f}s', flush=True)
            manifest['status'] = 'complete'
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        raise
    finally:
        for obj in writers:
            obj.close()
        manifest['timing'] = dict(timer.values, total_s=perf_counter()-timer.started)
        manifest_path.write_text(json.dumps(manifest, indent=2))
    print('Timing (seconds): '+json.dumps(manifest['timing']), flush=True)
    return out
