"""Local ND2 runner. Defaults: first XY, first 10 times, middle Z (provisional)."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

from droplet_analysis import Config, inspect_nd2, run, frame_map, read_plane, resolve_channel


def resolve_z(value, size):
    if value == 'all':
        return list(range(size))
    if value == 'middle':
        return [size//2]
    result = [int(x) for x in value.split(',')]
    if not result or len(set(result)) != len(result) or any(x < 0 or x >= size for x in result):
        raise ValueError(f'Z must be middle, all, or unique indices in 0..{size-1}')
    return result


def parse_sample_groups(value):
    """Sample1=0,1;Sample2=2,3. Every XY belongs to exactly one sample."""
    result = {}
    for group in value.split(';'):
        name, sep, indices = group.partition('=')
        if not sep or not name.strip():
            raise ValueError('Sample groups must look like "Sample1=0,1;Sample2=2,3"')
        for token in indices.split(','):
            token = token.strip()
            if not token.isdecimal():
                raise ValueError('Sample XY indices must be nonnegative integers')
            key = str(int(token))
            if key in result:
                raise ValueError(f'XY {key} is assigned more than once')
            result[key] = name.strip()
    return result


def resolve_settings(args, info):
    values = json.loads(args.config.read_text()) if args.config else {}
    cfg = Config(**values)
    mode = args.focus or cfg.focus_mode
    groups = parse_sample_groups(args.sample_groups) if args.sample_groups is not None else cfg.position_samples
    size_p = info['sizes'].get('P',1)
    if args.positions is not None:
        ps = resolve_z(args.positions, size_p) if args.positions != 'middle' else []
    elif args.position is not None:
        ps = [args.position]
    elif args.sample_groups is not None:
        ps = sorted(map(int, groups))
    elif cfg.positions is not None:
        ps = cfg.positions
    else:
        ps = [0]
    if not ps or any(p < 0 or p >= size_p for p in ps):
        raise ValueError('Requested XY positions do not exist')
    if args.z is not None:
        zs = resolve_z(args.z, info['sizes'].get('Z',1))
    elif cfg.z_indices is not None:
        zs = cfg.z_indices
    else:
        zs = resolve_z('all' if mode != 'fixed' else 'middle', info['sizes'].get('Z',1))
    if args.first is not None:
        first = None if args.first == 'all' else int(args.first)
    else:
        first = cfg.max_timepoints if cfg.max_timepoints is not None else 10
    cfg = replace(cfg, positions=ps, z_indices=zs, max_timepoints=first, focus_mode=mode,
                  position_samples=groups,
                  focus_reference_z=args.reference_z if args.reference_z is not None else cfg.focus_reference_z,
                  focus_channel=args.focus_channel if args.focus_channel is not None else cfg.focus_channel,
                  tracking_mode=args.tracking if args.tracking is not None else cfg.tracking_mode,
                  bf_channel=args.bf_channel if args.bf_channel is not None else cfg.bf_channel,
                  overlay_every=args.overlay_every if args.overlay_every is not None else values.get('overlay_every',1))
    cfg.validate()
    return cfg


def preview_z(path, output, position, cfg):
    """Read only the first acquired time at the requested XY, one Z at a time."""
    import nd2
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import uuid
    out = output/('z_preview_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    with nd2.ND2File(path) as f:
        mapping = frame_map(f.loop_indices)
        names = [c.channel.name for c in f.metadata.channels]
        channels = [resolve_channel(names, cfg.fam_channel, 'fam'), resolve_channel(names, cfg.cy5_channel, 'cy5')]
        bf = resolve_channel(names, cfg.bf_channel, 'bf', optional=True)
        if bf is not None:
            channels.append(bf)
        first = min(t for p,z,t in mapping if p == position)
        for z in sorted(z for p,z,t in mapping if p == position and t == first):
            a = read_plane(f, mapping[position,z,first])
            stride = max(1, int(np.ceil(max(a.shape[1:])/1000)))
            fig, axes = plt.subplots(1,len(channels),figsize=(6*len(channels),6))
            for ax, ch in zip(axes, channels):
                small = a[ch,::stride,::stride].copy()
                ax.imshow(small, cmap='gray', vmin=np.percentile(small,1), vmax=np.percentile(small,99.8))
                ax.set_title(names[ch]); ax.axis('off')
            fig.suptitle(f'XY {position} / Z {z} / T {first} (display contrast only)')
            fig.tight_layout(); fig.savefig(out/f'p{position:03d}_z{z:03d}.png', dpi=110); plt.close(fig)
            del a, small, fig, axes
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--output', type=Path, default=Path.home()/'Documents'/'droplet_results')
    positions = p.add_mutually_exclusive_group()
    positions.add_argument('--position', type=int, help='One zero-based XY index; default 0')
    positions.add_argument('--positions', help='all or comma-separated XY indices, e.g. 0,1,2,3')
    p.add_argument('--sample-groups', help='Quoted mapping, e.g. "Sample1=0,1;Sample2=2,3"; selects these XYs unless overridden')
    p.add_argument('--first', help='Number of initial timepoints or all; default 10 without config')
    p.add_argument('--z', help='middle, all, or indices e.g. 2,3; autofocus defaults to all candidates')
    p.add_argument('--focus', choices=('fixed','frame','droplet'), help='Fixed Z or focus selection per frame/per droplet')
    p.add_argument('--focus-channel', choices=('cy5','bf'), help='Focus image source; default Cy5')
    p.add_argument('--tracking',choices=('none','global','local'),help='Cy5 XY correction: local includes global correction')
    p.add_argument('--reference-z', type=int, help='Initial fixed-mask plane for autofocus; default middle candidate')
    p.add_argument('--bf-channel', help='Exact BF channel name or zero-based channel index')
    p.add_argument('--overlay-every', type=int, help='Save images/masks every N timepoints; measurements still use every timepoint')
    p.add_argument('--config', type=Path, help='Optional detection/measurement settings JSON')
    p.add_argument('--inspect', action='store_true')
    p.add_argument('--preview-z', action='store_true', help='Only save initial FAM/Cy5/BF images at each Z')
    p.add_argument('--no-plots', action='store_true')
    args = p.parse_args(argv)
    info = inspect_nd2(args.input)
    print(json.dumps(info, indent=2))
    if args.inspect:
        return
    try:
        cfg = resolve_settings(args, info)
    except (ValueError, TypeError) as exc:
        p.error(str(exc))
    if args.preview_z:
        for position in cfg.positions:
            print('Z previews:', preview_z(args.input, args.output, position, cfg))
        return
    if cfg.focus_mode == 'fixed' and args.z in (None,'middle') and args.config is None:
        zs = cfg.z_indices
        print(f'Using provisional middle Z={zs[0]}. Check --preview-z, then choose --z N if needed.', flush=True)
    available = info['sizes'].get('T',1)
    if cfg.max_timepoints is not None and cfg.max_timepoints > available:
        print(f'Only {available} timepoints exist; analyzing all available times.', flush=True)
    count = min(cfg.max_timepoints,available) if cfg.max_timepoints else available
    print(f'Sequential read: XY={cfg.positions}, Z={cfg.z_indices or "all"}, first {count} times; focus={cfg.focus_mode}; no input copy.', flush=True)
    out = run(args.input, args.output, cfg)
    print('Analysis complete:', out, flush=True)
    if not args.no_plots:
        started = perf_counter()
        from plot_droplet_timeseries import make_plots
        print('Plots:', make_plots(out), flush=True)
        print(f'Plotting time: {perf_counter()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
