"""Pixel-level map diagnostics: separate false-free from false-occupied errors.

No claim that map F1 alone implies safe planning. Use disjoint held-out
frames and report label prevalence and the Cartesian visible-area mask.
"""
import numpy as np
from .geometry import Geometry, project_occupancy


def _counts(p_occ, gt_occ, mask, threshold=.5):
    b=np.asarray(p_occ)>=threshold
    t=np.asarray(gt_occ)>=.5
    mask=np.asarray(mask,dtype=bool)
    if mask.shape!=b.shape or b.shape!=t.shape:
        raise ValueError('All shapes must match')
    b=b[mask];t=t[mask]
    tp=int((b&t).sum());tn=int((~b&~t).sum())
    fp=int((b&~t).sum());fn=int((~b&t).sum())
    return dict(tp=tp,tn=tn,fp=fp,fn=fn)


def _rates(c):
    tp,tn,fp,fn=(c[k] for k in ('tp','tn','fp','fn'))
    div=lambda a,b:float(a/b) if b else None
    return dict(n=tp+tn+fp+fn, prevalence_occ=div(tp+fn,tp+tn+fp+fn),
                iou_free=div(tn,tn+fp+fn),
                iou_occ=div(tp,tp+fp+fn),
                f1_occ=div(2*tp,2*tp+fp+fn),
                false_free_rate=div(fn,tp+fn),
                false_occupied_rate=div(fp,tn+fp),
                precision_occ=div(tp,tp+fp),
                recall_occ=div(tp,tp+fn))


def polar_counts(p_occ, gt_occ, threshold=.5, r_max=103., near_m=50.):
    if p_occ.shape!=gt_occ.shape:raise ValueError('Polar shapes differ')
    # Polar row centres, consistent with Geometry.project_occupancy.
    rr=((np.arange(p_occ.shape[0])+.5)*r_max/p_occ.shape[0])[:,None]
    full=np.ones(p_occ.shape,dtype=bool)
    near=np.broadcast_to(rr<=near_m+1.e-9,p_occ.shape)
    return {'full':_counts(p_occ,gt_occ,full,threshold),
            'near_0_50m':_counts(p_occ,gt_occ,near,threshold)}


def cartesian_counts(p_occ, gt_occ, geometry:Geometry, projection, threshold=.5,
                     outside='occupied'):
    pred,seen=project_occupancy(p_occ,geometry,method=projection,outside=outside)
    # Fix GT as bilinear projection across EVERY projection ablation.
    gt,_=project_occupancy(gt_occ,geometry,method='bilinear',outside='occupied')
    return _counts(pred,gt,seen,threshold)


def aggregate_counts(rows):
    all_keys=sorted(set((r['grid'],r['projection'],r['threshold'],r['outside']) for r in rows))
    out=[]
    for key in all_keys:
        matched=[r for r in rows if
                 (r['grid'],r['projection'],r['threshold'],r['outside'])==key]
        sums={name:sum(r[name] for r in matched) for name in ('tp','tn','fp','fn')}
        out.append(dict(grid=key[0],projection=key[1],threshold=key[2],outside=key[3],
                        n_frames=len(matched),**sums,**_rates(sums)))
    return out
