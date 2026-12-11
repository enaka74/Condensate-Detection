"""Local ND2 runner. Defaults: first XY, first 10 times, middle Z (provisional)."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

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
        first = min(t for p,z,t in mapping if p == position)
        for z in sorted(z for p,z,t in mapping if p == position and t == first):
            a = read_plane(f, mapping[position,z,first])
            stride = max(1, int(np.ceil(max(a.shape[1:])/1000)))
            fig, axes = plt.subplots(1,2,figsize=(12,6))
            for ax, ch in zip(axes, channels):
                small = a[ch,::stride,::stride].copy()
                ax.imshow(small, cmap='gray', vmin=np.percentile(small,1), vmax=np.percentile(small,99.8))
                ax.set_title(names[ch]); ax.axis('off')
            fig.suptitle(f'XY {position} / Z {z} / T {first} (display contrast only)')
            fig.tight_layout(); fig.savefig(out/f'z{z:03d}.png', dpi=110); plt.close(fig)
            del a, small, fig, axes
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--output', type=Path, default=Path.home()/'Documents'/'droplet_results')
    p.add_argument('--position', type=int, default=0, help='Zero-based XY index; default 0')
    p.add_argument('--first', type=int, default=10, help='Number of initial timepoints; default 10')
    p.add_argument('--z', default='middle', help='middle (provisional), all, or indices e.g. 2,3')
    p.add_argument('--config', type=Path, help='Optional detection/measurement settings JSON')
    p.add_argument('--inspect', action='store_true')
    p.add_argument('--preview-z', action='store_true', help='Only save initial FAM/Cy5 images at each Z')
    p.add_argument('--no-plots', action='store_true')
    args = p.parse_args(argv)
    info = inspect_nd2(args.input)
    print(json.dumps(info, indent=2))
    if args.inspect:
        return
    if not 0 <= args.position < info['sizes'].get('P',1):
        p.error('Requested XY position does not exist')
    if args.first < 1:
        p.error('--first must be positive')
    cfg = Config(**json.loads(args.config.read_text())) if args.config else Config()
    zs = resolve_z(args.z, info['sizes'].get('Z',1))
    cfg = replace(cfg, positions=[args.position], z_indices=zs, max_timepoints=args.first, overlay_every=1)
    cfg.validate()
    if args.preview_z:
        print('Z previews:', preview_z(args.input, args.output, args.position, cfg))
        return
    if args.z == 'middle':
        print(f'Using provisional middle Z={zs[0]}. Check --preview-z, then choose --z N if needed.', flush=True)
    available = info['sizes'].get('T',1)
    if args.first > available:
        print(f'Only {available} timepoints exist; analyzing all available times.', flush=True)
    print(f'Sequential read: XY={args.position}, Z={zs}, first {min(args.first,available)} times; no input copy.', flush=True)
    out = run(args.input, args.output, cfg)
    print('Analysis complete:', out, flush=True)
    if not args.no_plots:
        from plot_droplet_timeseries import make_plots
        print('Plots:', make_plots(out), flush=True)


if __name__ == '__main__':
    main()
