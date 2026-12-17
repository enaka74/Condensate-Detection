"""Bounded Cy5 tracking with fixed radii and immutable appearance templates.

Only one reduced common-Z reference and cropped droplet templates are retained.
Coordinates move; quantitative fluorescence images are never warped/rescaled.
"""
from dataclasses import replace

import numpy as np
from scipy import ndimage as ndi, signal
from skimage.registration import phase_cross_correlation


def normalized_correlation(a, b):
    a, b = np.asarray(a,float).ravel(), np.asarray(b,float).ravel()
    a, b = a-a.mean(), b-b.mean()
    den = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den > 1e-10 else np.nan


def patch(image, center, half):
    yy,xx = np.mgrid[-half:half+1,-half:half+1]
    return ndi.map_coordinates(image,[yy+center[0],xx+center[1]],order=1,
                              mode='constant',cval=0.).astype(float)


def thumbnail(image, stride):
    a = ndi.gaussian_filter(np.asarray(image,dtype=np.float32),stride/2)[::stride,::stride].copy()
    bg, high = np.percentile(a,(10,99))
    if high <= bg:
        return np.zeros_like(a)
    return np.sqrt(np.clip((a-bg)/(high-bg),0,2))


def shifted_labels(circles, shape, valid_ids=None):
    """All geometry for scoring; overlapping pixels are -1 and never overwritten."""
    labels = np.zeros(shape,np.int32)
    for c in circles:
        if c.excluded or (valid_ids is not None and c.droplet_id not in valid_ids):
            continue
        cy,cx,r = c.center_y_px,c.center_x_px,c.radius_px
        y0,x0 = max(0,int(np.floor(cy-r))),max(0,int(np.floor(cx-r)))
        y1,x1 = min(shape[0],int(np.ceil(cy+r))+1),min(shape[1],int(np.ceil(cx+r))+1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy,xx = np.mgrid[y0:y1,x0:x1]
        disk = (yy-cy)**2+(xx-cx)**2 < r*r*(1-1e-12)
        view = labels[y0:y1,x0:x1]
        conflict = disk & (view != 0)
        view[disk & ~conflict] = c.droplet_id
        view[conflict] = -1
    return labels


def reject_collisions(circles, results, shape):
    """Reject both overlapping tracks, including conflicts with predicted tracks.

No radius changes after initialization. Do not allow a valid track to take the
place of a temporarily invisible neighbor whose predicted disk occupies it.
"""
    def reject(did,flag):
        r = results[did]
        r['tracking_valid'] = 0
        r['tracking_qc'] = ';'.join(filter(None,(r['tracking_qc'],flag)))
    for i,c in enumerate(circles):
        if c.center_y_px-c.radius_px < 0 or c.center_x_px-c.radius_px < 0 or \
           c.center_y_px+c.radius_px >= shape[0] or c.center_x_px+c.radius_px >= shape[1]:
            reject(c.droplet_id,'tracking_out_of_frame')
        for other in circles[i+1:]:
            distance = np.hypot(c.center_y_px-other.center_y_px,c.center_x_px-other.center_x_px)
            if distance < c.radius_px+other.radius_px-1e-6:
                reject(c.droplet_id,'tracking_overlap')
                reject(other.droplet_id,'tracking_overlap')


def moving_exclusion(reference, global_shift, circles, px, cfg, results):
    # Preserve rejected/irregular initial water regions under common drift, then
    # exclude padded unshrunk circles at their current (or predicted) positions.
    # Uncertain tracks get their full local search margin excluded as well.
    result = ndi.shift(reference.astype(np.uint8),global_shift,order=0,
                       mode='constant',cval=1,prefilter=False).astype(bool)
    expanded = [replace(c, fitted_radius_px=c.fitted_radius_px+
                        (.5 if results[c.droplet_id]['tracking_valid'] else cfg.tracking_local_max_shift_um)/px,
                        radius_scale=1.) for c in circles]
    result |= shifted_labels(expanded,reference.shape) != 0
    return result


class MotionTracker:
    def __init__(self, circles, image, px, cfg):
        self.circles = [replace(c) for c in circles if not c.excluded]
        self.px, self.cfg, self.shape = px,cfg,image.shape
        self.stride = max(2,int(np.ceil(max(image.shape)/768)))
        self.reference = thumbnail(image,self.stride)
        self.global_shift = np.zeros(2)
        self.centers = {c.droplet_id:np.array([c.center_y_px,c.center_x_px]) for c in self.circles}
        self.center_global = {did:np.zeros(2) for did in self.centers}
        self.templates = {}
        d = cfg.tracking_downsample
        smooth = ndi.gaussian_filter(np.asarray(image,dtype=np.float32),max(.5/px,d/2))[::d,::d].copy()
        for c in self.circles:
            center = self.centers[c.droplet_id]
            half = int(np.ceil((c.fitted_radius_px+cfg.background_ring_um/px)/d))
            a = patch(smooth,center/d,half)
            yy,xx = np.mgrid[-half:half+1,-half:half+1]
            radius = np.hypot(yy,xx)*d
            allowed = np.ones(a.shape,bool)
            for other in self.circles:
                if other.droplet_id != c.droplet_id:
                    allowed &= np.hypot(yy*d+center[0]-other.center_y_px,
                                        xx*d+center[1]-other.center_x_px) > other.fitted_radius_px+1/px
            weights = ((radius > .25*c.fitted_radius_px) &
                       (radius < c.fitted_radius_px+2/px) & allowed).astype(float)
            inside = (radius < .8*c.fitted_radius_px) & allowed
            outside = (radius > c.fitted_radius_px+1/px) & allowed
            self.templates[c.droplet_id] = (a,weights,inside,outside,half)

    def start_frame(self, image=None, initial=False):
        if initial:
            return dict(valid=True,shift=self.global_shift.copy(),qc='')
        if image is None:
            return dict(valid=False,shift=self.global_shift.copy(),qc='tracking_anchor_z_missing')
        current = thumbnail(image,self.stride)
        if np.std(current) < 1e-6 or np.std(self.reference) < 1e-6:
            return dict(valid=False,shift=self.global_shift.copy(),qc='tracking_global_low_signal')
        shift,_,_ = phase_cross_correlation(self.reference,current,upsample_factor=10,normalization=None)
        delta = -np.asarray(shift)*self.stride
        aligned = ndi.shift(current,shift,order=1,mode='constant',cval=np.nan,prefilter=False)
        valid = np.isfinite(aligned)
        corr = normalized_correlation(self.reference[valid],aligned[valid])
        qc = ''
        if not np.isfinite(corr) or corr < self.cfg.tracking_global_min_correlation:
            qc = 'tracking_global_ambiguous'
        elif np.linalg.norm(delta)*self.px > self.cfg.tracking_global_max_shift_um:
            qc = 'tracking_global_limit'
        if qc:
            return dict(valid=False,shift=self.global_shift.copy(),qc=qc)
        self.global_shift = self.global_shift+delta
        self.reference = current  # Reduced array only; never a view of the CYX frame.
        return dict(valid=True,shift=self.global_shift.copy(),qc='',correlation=corr)

    def locate(self, image, global_state):
        cfg,px,d = self.cfg,self.px,self.cfg.tracking_downsample
        smooth = ndi.gaussian_filter(np.asarray(image,dtype=np.float32),max(.5/px,d/2))[::d,::d].copy()
        expected = {did:center+global_state['shift']-self.center_global[did]
                    for did,center in self.centers.items()}
        located, results = [], {}
        for c in self.circles:
            did = c.droplet_id
            origin = np.array([c.center_y_px,c.center_x_px])
            predicted = expected[did]
            nearest = min((np.linalg.norm(predicted-v) for key,v in expected.items() if key != did),default=np.inf)
            limit = min(cfg.tracking_local_max_shift_um/px,
                        cfg.tracking_radius_fraction*c.radius_px,cfg.tracking_neighbor_fraction*nearest)
            result = dict(tracking_valid=0,tracking_correlation=np.nan,tracking_peak_margin=np.nan,
                tracking_snr=np.nan,tracking_local_y_px=0.,tracking_local_x_px=0.,
                tracking_limit_um=limit*px,tracking_qc=global_state['qc'],
                global_shift_y_px=float(global_state['shift'][0]),global_shift_x_px=float(global_state['shift'][1]))
            center = predicted.copy()
            template,w,inside,outside,half = self.templates[did]
            if global_state['valid'] and w.sum() >= 16 and min(inside.sum(),outside.sum()) >= 16:
                n = int(np.ceil(limit/d))+1 if cfg.tracking_mode == 'local' else 0
                search = patch(smooth,predicted/d,half+n)
                mean = np.sum(w*template)/w.sum()
                ref = (template-mean)*w
                energy = np.sum(w*(template-mean)**2)
                sums = signal.correlate(search,w,mode='valid',method='fft')
                squares = signal.correlate(search*search,w,mode='valid',method='fft')
                variance = np.maximum(squares-sums*sums/w.sum(),0)
                numerator = signal.correlate(search,ref,mode='valid',method='fft')
                denom = np.sqrt(variance*energy)
                ncc = np.divide(numerator,denom,out=np.full_like(numerator,-np.inf),where=denom>1e-8)
                yy,xx = np.mgrid[-n:n+1,-n:n+1]
                permitted = np.hypot(yy,xx)*d <= limit+1e-6
                ncc[~permitted] = -np.inf
                by,bx = np.unravel_index(np.argmax(ncc),ncc.shape)
                score = float(ncc[by,bx])
                result['tracking_correlation'] = score if np.isfinite(score) else np.nan
                residual = np.array([by-n,bx-n],float)
                flags = []
                if np.any(predicted/d-(half+n) < 0) or np.any(predicted/d+(half+n) >= np.array(smooth.shape)-1):
                    flags.append('tracking_edge_context')
                if not np.isfinite(score) or score < cfg.tracking_min_correlation:
                    flags.append('tracking_low_correlation')
                if n and np.isfinite(score):
                    maxima = (ncc == ndi.maximum_filter(ncc,size=3,mode='constant',cval=-np.inf)) & np.isfinite(ncc)
                    separated = np.hypot(yy-(by-n),xx-(bx-n))*d >= max(1/px,.1*c.radius_px)
                    others = ncc[maxima & separated]
                    margin = score-float(np.max(others)) if others.size else 1.
                    result['tracking_peak_margin'] = margin
                    if margin <= cfg.tracking_ambiguity_margin:
                        flags.append('tracking_ambiguous')
                    for axis,(b,other) in enumerate(((by,bx),(bx,by))):
                        line = ncc[:,other] if axis == 0 else ncc[other,:]
                        if 0 < b < len(line)-1 and np.isfinite(line[b-1:b+2]).all():
                            curvature = line[b-1]-2*line[b]+line[b+1]
                            if curvature < -1e-10:
                                residual[axis] += np.clip(.5*(line[b-1]-line[b+1])/curvature,-.5,.5)
                    # A peak at the search boundary cannot establish that the
                    # true displacement lies inside the permitted neighborhood.
                    if np.linalg.norm(residual)*d >= max(0,limit-.5*d):
                        flags.append('tracking_local_limit')
                candidate = predicted+residual*d
                matched = patch(smooth,candidate/d,half)
                bg = float(np.median(matched[outside]))
                noise = max(1.,float(1.4826*np.median(np.abs(matched[outside]-bg))))
                snr = (float(np.mean(matched[inside]))-bg)/noise
                result['tracking_snr'] = snr
                if snr < cfg.focus_min_snr:
                    flags.append('tracking_low_signal')
                if not flags:
                    center = candidate
                    result['tracking_valid'] = 1
                    result['tracking_local_y_px'],result['tracking_local_x_px'] = map(float,residual*d)
                result['tracking_qc'] = ';'.join(flags)
            elif global_state['valid']:
                result['tracking_qc'] = 'tracking_template_unusable'
            result['shift_y_px'],result['shift_x_px'] = map(float,center-origin)
            results[did] = result
            located.append(replace(c,center_y_px=float(center[0]),center_x_px=float(center[1])))
        reject_collisions(located,results,image.shape)
        return located,results

    def commit(self, circles, results):
        for c in circles:
            if results[c.droplet_id]['tracking_valid']:
                self.centers[c.droplet_id] = np.array([c.center_y_px,c.center_x_px])
                self.center_global[c.droplet_id] = self.global_shift.copy()
