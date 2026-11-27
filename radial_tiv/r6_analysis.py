"""R6 diagnostic helpers: GT-lattice reference and paired outcome classification.

A GT search failure is NOT a physical infeasibility certificate: the lattice is
forward-only, heading quantized, has a finite expansion cap and sampled collision
checks. This module intentionally avoids 'true unreachable' terminology.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np

VERSION = 'r6_gt_reference_1'

def classify(gt, pred):
    """Classify two searches with identical lattice/settings and endpoints."""
    g = not int(gt['gt_planner_failed'])
    p = not int(pred['planner_failed'])
    if g and p:
        return 'both_return_path'
    if g and not p:
        return 'pred_no_path_gt_lattice_returned'
    if not g and p:
        return 'pred_returned_gt_lattice_no_path'
    return 'both_no_path'

def summary(rows, field, keys):
    """Non-pooled seed/sequence summaries; denominator is explicit."""
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    ret=[]
    for key, group in sorted(groups.items()):
        vals=np.asarray([int(r[field]) for r in group],dtype=np.float64)
        ret.append({**dict(zip(keys,key)), 'n_episodes':len(group),
                    field+'_n':int(vals.sum()), field+'_pct':float(100*np.mean(vals))})
    return ret

def paired_cluster_bootstrap(rows, method, seed, draws=2000, seed_value=626):
    """CI clustered by sequence, never pretend frames are independent."""
    group=[r for r in rows if r['seed']==seed and r['method']==method]
    if not group:return None
    clusters=sorted({r['sequence_id'] for r in group})
    if not all(clusters):raise ValueError('Missing sequence IDs')
    bycluster=[[r for r in group if r['sequence_id']==c] for c in clusters]
    delta=np.asarray([int(r['pred_vehicle_safe_success'])-int(r['gt_vehicle_safe_success'])
                      for r in group],dtype=float)
    ci=(None,None)
    if len(clusters)>1:
        rng=np.random.default_rng(seed_value)
        boots=[]
        for _ in range(draws):
            groups=[bycluster[int(k)] for k in rng.integers(0,len(clusters),size=len(clusters))]
            array=[int(r['pred_vehicle_safe_success'])-int(r['gt_vehicle_safe_success'])
                   for sub in groups for r in sub]
            boots.append(float(100*np.mean(array)))
        ci=tuple(map(float,np.percentile(boots,[2.5,97.5])))
    return {'seed':seed,'method':method,'n':len(group),'n_sequences':len(clusters),
            'delta_pred_minus_gt_vehicle_safe_pp':float(100*np.mean(delta)),
            'ci95_low_pp':ci[0],'ci95_high_pp':ci[1],
            'note':'paired cluster bootstrap on test sequences; exploratory with 4 sequences'}
