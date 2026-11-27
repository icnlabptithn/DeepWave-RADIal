"""Offline delayed-map versus updated-map replay on PRE-REGISTERED Cartesian maps.

This is NOT closed-loop driving, moving-object prediction, or ego-motion
compensation. The user must supply spatially aligned 200x200 Cartesian maps.
Replaying unregistered ego-centric radar frames is forbidden.
"""
from pathlib import Path
import numpy as np
from .planning import astar_4,connectivity,nearest_free_cell,risk_field,evaluate_path
from .revision import geometry_from
from .io import atomic_csv,read_csv,ensure_protocol,sha_file

_REQUIRED={'pair_id','sequence_id','t_prev_s','t_now_s','stale_p_cart_path',
 'updated_p_cart_path','current_gt_cart_path','start_x_m','start_y_m',
 'goal_x_m','goal_y_m','registration_rms_m','registration_method'}


def load_grid(path,shape):
    p=Path(path)
    if not p.is_file():raise FileNotFoundError(p)
    x=np.load(p,allow_pickle=False)
    if x.shape!=shape or not np.isfinite(x).all() or np.min(x)<0 or np.max(x)>1:
        raise ValueError(f'{p}: expected registered occupancy array {shape} in [0,1]')
    return x.astype(np.float32)


def temporal_replay(cfg,pairs_csv,out, max_registration_rms_m=.2, assumed_speed_mps=5.):
    out=Path(out);geo=geometry_from(cfg);raw=read_csv(pairs_csv)
    if not raw or not _REQUIRED.issubset(raw[0]):raise ValueError('Registered pairs CSV missing required columns')
    if assumed_speed_mps<0:raise ValueError('Invalid speed')
    if len({r['pair_id'] for r in raw})!=len(raw):raise ValueError('Duplicate temporal pair_id')
    # The paths and content are explicit user-supplied registration evidence.
    hashes=[]
    for item in raw:
        for k in ('stale_p_cart_path','updated_p_cart_path','current_gt_cart_path'):
            hashes.append((str(Path(item[k]).resolve()),sha_file(item[k])))
    ensure_protocol(out,{'pair_sha':sha_file(pairs_csv),'map_shas':hashes,
        'geometry':cfg['geometry'],'speed':assumed_speed_mps,
        'registration_threshold_m':max_registration_rms_m,
        'temporal_code_sha256':sha_file(Path(__file__)),
        'planning_code_sha256':sha_file(Path(__file__).parent/'planning.py')})
    parts=out/'parts';parts.mkdir(exist_ok=True)
    shape=geo.coords()[0].shape
    for k,item in enumerate(raw):
        pid=item['pair_id']
        if not pid or '/' in pid or '\\' in pid or '..' in pid:raise ValueError('Unsafe pair_id')
        result=parts/(pid+'.csv')
        if result.exists():
            if len(read_csv(result))==2:continue
            raise RuntimeError(f'Incomplete temporal pair {result}')
        dt=float(item['t_now_s'])-float(item['t_prev_s'])
        error=float(item['registration_rms_m'])
        if not (np.isfinite(dt) and dt>0 and np.isfinite(error) and 0<=error<=max_registration_rms_m):
            raise ValueError('Invalid time order or insufficient spatial registration')
        if len(item['registration_method'].strip())<4:raise ValueError('Registration method must be documented')
        stale=load_grid(item['stale_p_cart_path'],shape)
        updated=load_grid(item['updated_p_cart_path'],shape)
        truth=load_grid(item['current_gt_cart_path'],shape)>=.5
        requested=[geo.to_cell(float(item[f'{prefix}_x_m']),float(item[f'{prefix}_y_m'])) for prefix in ('start','goal')]
        ends=[nearest_free_cell(e,~truth)[0] for e in requested]
        rows=[]
        for name,p in [('stale_delayed_map',stale),('updated_replan',updated)]:
            blocked=p>=.5
            comp=connectivity(blocked)
            if None in ends:reason='no_gt_endpoints';path=None;expanded=0
            elif blocked[ends[0]] or blocked[ends[1]]:reason='blocked_endpoint';path=None;expanded=0
            elif comp[ends[0]]!=comp[ends[1]]:reason='disconnected';path=None;expanded=0
            else:
                risk=risk_field(p,blocked,speed_mps=assumed_speed_mps,mode='speed')
                path,stats=astar_4(blocked,risk,*ends,geo.resolution,lambda_risk=1.,labels=comp,return_info=True)
                expanded=stats['expanded'];reason='none' if path is not None else 'search_failed'
            results=evaluate_path(path,truth,geo.resolution)
            rows.append(dict(pair_id=pid,sequence_id=item['sequence_id'],delay_s=dt,
                registration_rms_m=error,registration_method=item['registration_method'],
                method=name,reason=reason,astar_expanded=expanded,**results))
        atomic_csv(result,rows)
        if k%10==0:print('TEMPORAL',k+1,'/',len(raw),flush=True)
    joined=[]
    for item in raw:joined.extend(read_csv(parts/(item['pair_id']+'.csv')))
    atomic_csv(out/'temporal_per_pair.csv',joined)
    summaries=[]
    for method in ('stale_delayed_map','updated_replan'):
        records=[r for r in joined if r['method']==method];n=len(records)
        for grouping in ('all', 'sequence'):
            keys=['all'] if grouping=='all' else sorted(set(r['sequence_id'] for r in records))
            for key in keys:
                subset=records if grouping=='all' else [r for r in records if r['sequence_id']==key]
                summaries.append(dict(method=method,grouping=grouping,group=key,n=len(subset),
                    failure_pct=100*np.mean([int(r['failed']) for r in subset]),
                    collision_pct_all=100*np.mean([int(r['collision']) for r in subset]),
                    safe_success_pct=100*np.mean([int(r['safe_success']) for r in subset]),
                    mean_delay_s=np.mean([float(r['delay_s']) for r in subset]),
                    note='registered map comparison; no vehicle dynamics or true closed-loop control'))
    atomic_csv(out/'temporal_summary.csv',summaries)
    return summaries
