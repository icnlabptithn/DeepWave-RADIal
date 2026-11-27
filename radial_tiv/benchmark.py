"""Paired manuscript revision benchmark; never substitutes synthetic scores for RADIal.

All methods share exact frame IDs, initial endpoints, ground truth, grid and
failure/collision definitions. Existing original paper episode list is NOT
included in the uploaded repository, so comparisons with its Table II are
NOT valid unless the original episode manifest is recovered.
"""
from pathlib import Path
import csv
import time

import numpy as np
from scipy.stats import binomtest

from .geometry import project_occupancy
from .planning import (astar_4, connectivity, inflated_occupancy, clearance_risk,
                       evaluate_path, nearest_free_cell, risk_field)
from scipy.ndimage import distance_transform_edt


def load_maps(path, strict_paper_shape=True):
    with np.load(path, allow_pickle=False) as src:
        keys = set(src.files)
        if 'p_occ' in keys:
            pred = src['p_occ']
        elif 'p_free' in keys:
            pred = 1.0 - src['p_free']
        else:
            raise ValueError(f'{path}: expected p_occ or p_free')
        if 'gt_occ' in keys:
            gt = src['gt_occ']
        elif 'gt_free' in keys:
            gt = 1.0 - src['gt_free']
        else:
            raise ValueError(f'{path}: expected gt_occ or gt_free')
        speed = float(src['speed_mps']) if 'speed_mps' in keys else None
    pred, gt = np.squeeze(pred), np.squeeze(gt)
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError(f'{path}: expected matching 2-D arrays, got {pred.shape}, {gt.shape}')
    if strict_paper_shape and pred.shape != (256,224):
        raise ValueError(f'{path}: paper uses (256,224), got {pred.shape}; use explicit --allow-other-shape for diagnostics only')
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError(f'{path}: nonfinite inputs')
    if np.min(pred) < 0 or np.max(pred) > 1 or np.min(gt) < 0 or np.max(gt) > 1:
        raise ValueError(f'{path}: occupancy must be in [0,1]')
    return np.asarray(pred,dtype=np.float32), np.asarray(gt,dtype=np.float32), speed


def read_episodes(path):
    needed={'frame_id','start_x_m','start_y_m','goal_x_m','goal_y_m'}
    with open(path, encoding='utf-8',newline='') as fh:
        rd=csv.DictReader(fh)
        if not needed.issubset(rd.fieldnames or ()):
            raise ValueError(f'CSV must contain {sorted(needed)}')
        rows=[]
        for k,entry in enumerate(rd):
            e=dict(entry)
            e['episode_id']=e.get('episode_id') or f'episode_{k:05d}'
            if ('/' in e['episode_id'] or '\\' in e['episode_id'] or
                '..' in e['episode_id'] or not e['episode_id']):
                raise ValueError('Unsafe episode_id')
            for field in needed-{'frame_id'}:
                e[field]=float(e[field])
            if e.get('speed_mps','') not in (None,''):
                e['speed_mps']=float(e['speed_mps'])
            else:
                e['speed_mps']=None
            if any(not np.isfinite(e[k]) for k in needed-{'frame_id'}):
                raise ValueError(f'Nonfinite episode coordinates: {k}')
            if not e['frame_id'] or '/' in e['frame_id'] or '\\' in e['frame_id'] or '..' in e['frame_id']:
                raise ValueError('Invalid frame_id path')
            rows.append(e)
    if not rows:
        raise ValueError('No episodes in CSV')
    if len(set(e['episode_id'] for e in rows)) != len(rows):
        raise ValueError('Duplicate episode IDs')
    return rows


def make_conditions(thresholds=(.3,.4,.5,.6), lambdas=(0.,1.,2.,3.,4.),
                    speeds=(5.,10.,15.,20.), inflation_radius_m=1.0):
    cond=[]
    def add(suite, projection, policy, threshold=.5, lam=1., speed_override=None, outside='occupied'):
        cond.append(dict(suite=suite, projection=projection, policy=policy,
                         threshold=float(threshold), lambda_risk=float(lam),
                         speed_override=speed_override, outside=outside, inflation_radius_m=float(inflation_radius_m)))
    for pol in ('gt_astar','pred_astar','pointwise','density_only','density','speed'):
        add('main','bilinear',pol)
    for meth in ('nearest','bilinear','conservative5','max_overlap_bound'):
        for pol in ('pred_astar','density'):
            add('projection',meth,pol)
    for pol in ('hard_inflation','soft_inflation','clearance'):
        add('inflation','bilinear',pol)
    # Safety rationale for outside-FOV occupancy needs an explicit toggle.
    for outside in ('occupied','free'):
        add('outside_policy','bilinear','density',outside=outside)
    for threshold in thresholds:
        for pol in ('pred_astar','density'):
            add('threshold','bilinear',pol,threshold=threshold)
    for lam in lambdas:
        for pol in ('density','speed'):
            add('lambda','bilinear',pol,lam=lam)
    for speed in speeds:
        add('speed_cost_only','bilinear','speed',speed_override=float(speed))
    return cond


def evaluate_episodes(episodes, prediction_dir, geometry, conditions,
                      *, endpoint_mode='gt', strict_shape=True,
                      fixed_speed_mps=None, return_paths=False):
    if endpoint_mode not in ('gt','pred','fixed'):
        raise ValueError('endpoint_mode must be gt, pred or fixed')
    prediction_dir=Path(prediction_dir)
    data=[]
    cache={}
    for episode in episodes:
        fid=episode['frame_id']
        if fid not in cache:
            src=prediction_dir / f'{fid}.npz'
            if not src.exists():
                raise FileNotFoundError(f'Missing prediction cache: {src}')
            cache[fid]=load_maps(src, strict_paper_shape=strict_shape)
        p, gt, recorded_speed=cache[fid]
        sequence_id=episode.get('sequence_id','') or ''
        scene_type=episode.get('scene_type','') or episode.get('difficulty','') or ''
        speed=(episode['speed_mps'] if episode['speed_mps'] is not None else
               recorded_speed if recorded_speed is not None else fixed_speed_mps)
        if speed is None and any(c['policy']=='speed' and c['speed_override'] is None for c in conditions):
            raise ValueError(f'{fid}: speed missing. Supply speed_mps in CSV/cache or --fixed-speed (explicit sensitivity assumption).')
        if speed is not None and (not np.isfinite(speed) or speed < 0):
            raise ValueError(f'{fid}: invalid speed {speed}')
        gt_map,_=project_occupancy(gt, geometry, method='bilinear',outside='occupied')
        gt_blocked=gt_map >= .5
        coords=[(episode['start_x_m'],episode['start_y_m']),
                (episode['goal_x_m'],episode['goal_y_m'])]
        outside_endpoint=any((not geometry.x_min<=x<geometry.x_max or
                              not geometry.y_min<=y<geometry.y_max) for x,y in coords)
        requested=(geometry.to_cell(*coords[0]),geometry.to_cell(*coords[1]))
        gt_end=[]; gt_rel=[]
        for v in requested:
            if endpoint_mode=='fixed':
                gt_end.append(v);gt_rel.append(0.)
            else:
                pp,dist=nearest_free_cell(v,~gt_blocked)
                gt_end.append(pp);gt_rel.append(dist*geometry.resolution)
        gt_components=connectivity(gt_blocked)
        # Build each projection only once per frame, not once per risk weight.
        projections={}
        projection_times={}
        for c in conditions:
            key=(c['projection'],c['outside'])
            if key not in projections:
                tproj=time.perf_counter()
                pp,_=project_occupancy(p,geometry,method=c['projection'], outside=c['outside'])
                projection_times[key]=1000*(time.perf_counter()-tproj)
                projections[key]=pp
        threshold_cache={}
        for c in conditions:
            trisk=time.perf_counter()
            pol=c['policy']; key=(c['projection'],c['outside'],c['threshold'])
            if pol=='gt_astar':
                blocked=gt_blocked
                field=np.zeros_like(gt_map)
                start,goal=gt_end
                component=gt_components
                reloc=gt_rel
                reason=('outside_grid' if outside_endpoint else
                        'no_gt_free' if start is None or goal is None else
                        'blocked_endpoint' if gt_blocked[start] or gt_blocked[goal] else
                        'disconnected' if component[start]!=component[goal] else 'none')
            else:
                if key not in threshold_cache:
                    p_cart=projections[(c['projection'],c['outside'])]
                    binary=p_cart>=c['threshold']
                    threshold_cache[key]=(p_cart,binary,connectivity(binary))
                p_cart,blocked,component=threshold_cache[key]
                if pol=='hard_inflation':
                    blocked=inflated_occupancy(blocked,c['inflation_radius_m'],geometry.resolution)
                    component=connectivity(blocked)
                if endpoint_mode in ('gt','fixed'):
                    start,goal=gt_end
                    reloc=gt_rel
                else:
                    start,dist1=nearest_free_cell(requested[0],~blocked)
                    goal,dist2=nearest_free_cell(requested[1],~blocked)
                    reloc=[dist1*geometry.resolution,dist2*geometry.resolution]
                if outside_endpoint:
                    reason='outside_grid'
                elif start is None or goal is None:
                    reason='no_free_cell'
                elif blocked[start] or blocked[goal]:
                    reason='blocked_endpoint'
                elif component[start]!=component[goal]:
                    reason='disconnected'
                else:
                    reason='none'
                effective_speed=(c['speed_override'] if c['speed_override'] is not None else speed)
                if pol=='pred_astar':
                    field=np.zeros_like(p_cart)
                elif pol in ('clearance','soft_inflation'):
                    field=clearance_risk(blocked,geometry.resolution,
                        decay_m=c['inflation_radius_m'],
                        mode='exponential' if pol=='clearance' else 'linear')
                elif pol=='hard_inflation':
                    field=np.zeros_like(p_cart)
                else:
                    field=risk_field(p_cart,blocked,alpha=(0. if pol=='density_only' else 1.),beta=1.,
                                     speed_mps=effective_speed if effective_speed is not None else 10.,
                                     v0=10.,mode=('pointwise' if pol=='pointwise' else
                                                   'density' if pol in ('density','density_only') else 'speed'),
                                     window=5)
            risk_ms=1000*(time.perf_counter()-trisk)
            tsearch=time.perf_counter()
            if reason!='none':
                path=None; search_info={'expanded':0,'popped':0}
            else:
                path,search_info=astar_4(blocked,field,start,goal,
                    geometry.resolution,lambda_risk=(0. if pol in ('pred_astar','gt_astar','hard_inflation') else c['lambda_risk']),
                    labels=component,return_info=True)
            astar_ms=1000*(time.perf_counter()-tsearch)
            if path is None and reason=='none':reason='search_failed'
            stats=evaluate_path(path,gt_blocked,geometry.resolution)
            if path is None:
                min_clearance=None;turn_count=0;route_false_free_n=0;route_nodes=0
            else:
                gt_dist=distance_transform_edt(~gt_blocked)*geometry.resolution
                min_clearance=float(min(gt_dist[q] for q in path))
                step=np.diff(np.array(path,dtype=int),axis=0)
                turn_count=int(np.count_nonzero(np.any(step[1:]!=step[:-1],axis=1))) if len(step)>1 else 0
                route_false_free_n=int(sum(gt_blocked[q] for q in path))
                route_nodes=len(path)
            item={
                'episode_id':episode['episode_id'], 'frame_id':fid,
                'sequence_id':sequence_id,'scene_type':scene_type,
                'original_endpoint_outside_grid':int(outside_endpoint),
                'start_x_m':episode['start_x_m'],'start_y_m':episode['start_y_m'],
                'goal_x_m':episode['goal_x_m'],'goal_y_m':episode['goal_y_m'],
                'requested_distance_m':float(np.hypot(episode['goal_x_m']-episode['start_x_m'],
                                                      episode['goal_y_m']-episode['start_y_m'])),
                'suite':c['suite'], 'projection':c['projection'], 'policy':pol,
                'outside':c['outside'], 'threshold':c['threshold'],
                'lambda_risk':c['lambda_risk'],'inflation_radius_m':c['inflation_radius_m'],
                'speed_mps': float(c['speed_override'] if c['speed_override'] is not None else
                                   speed if speed is not None else -1.),
                'speed_setting_mps':c['speed_override'],
                'endpoint_mode':endpoint_mode, 'reason':reason,
                'projection_ms':projection_times.get((c['projection'],c['outside']),0.) if pol!='gt_astar' else 0.,
                'risk_plus_connectivity_ms':risk_ms, 'astar_ms':astar_ms,
                'astar_expanded':int(search_info['expanded']),'astar_popped':int(search_info['popped']),
                'start_reloc_m':float(reloc[0]),'goal_reloc_m':float(reloc[1]),
                'min_gt_center_clearance_m':min_clearance,'path_90deg_turns':turn_count,
                'route_false_free_cells':route_false_free_n,'route_nodes':route_nodes,
                **stats}
            if return_paths:item['path_cells']=path
            data.append(item)
    return data


def summarize(rows):
    from collections import defaultdict
    bins=defaultdict(list)
    ignore={'episode_id','frame_id','sequence_id','scene_type','original_endpoint_outside_grid','start_x_m','start_y_m','goal_x_m','goal_y_m','requested_distance_m','speed_mps','reason','start_reloc_m','goal_reloc_m','failed','collision','path_length_m','safe_success','projection_ms','risk_plus_connectivity_ms','astar_ms','astar_expanded','astar_popped','min_gt_center_clearance_m','path_90deg_turns','route_false_free_cells','route_nodes','path_cells'}
    for r in rows:
        key=tuple((k,r[k]) for k in sorted(set(r)-ignore))
        bins[key].append(r)
    summary=[]
    for key,group in bins.items():
        n=len(group); fails=sum(r['failed'] for r in group)
        collisions=sum(r['collision'] for r in group)
        successes=n-fails
        lengths=[r['path_length_m'] for r in group if r['path_length_m'] is not None]
        item=dict(key)
        reasons={reason:sum(r['reason']==reason for r in group) for reason in sorted(set(r['reason'] for r in group))}
        item.update(n=n,fail_n=fails,collision_n=collisions,
                    blocked_endpoint_n=reasons.get('blocked_endpoint',0),
                    outside_grid_n=reasons.get('outside_grid',0),
                    disconnected_n=reasons.get('disconnected',0),
                    no_free_n=reasons.get('no_free_cell',0)+reasons.get('no_gt_free',0),
                    search_failed_n=reasons.get('search_failed',0),
                    safe_success_n=sum(r['safe_success'] for r in group),
                    fail_pct=100*fails/n,collision_pct_all=100*collisions/n,
                    collision_pct_conditional=(100*collisions/successes if successes else None),
                    safe_success_pct=100*sum(r['safe_success'] for r in group)/n,
                    avg_path_m=float(np.mean(lengths)) if lengths else None,
                    avg_start_relocation_m=float(np.mean([r['start_reloc_m'] for r in group])),
                    avg_goal_relocation_m=float(np.mean([r['goal_reloc_m'] for r in group])),
                    avg_projection_ms=float(np.mean([r.get('projection_ms',0.) for r in group])),
                    avg_risk_plus_connectivity_ms=float(np.mean([r.get('risk_plus_connectivity_ms',0.) for r in group])),
                    avg_astar_ms=float(np.mean([r.get('astar_ms',0.) for r in group])),
                    p95_astar_ms=float(np.percentile([r['astar_ms'] for r in group],95)),
                    mean_astar_expanded=float(np.mean([r['astar_expanded'] for r in group])),
                    mean_astar_expanded_returned=float(np.mean([r['astar_expanded'] for r in group if not r['failed']])) if successes else None,
                    mean_astar_ms_returned=float(np.mean([r['astar_ms'] for r in group if not r['failed']])) if successes else None,
                    mean_astar_ms_failed=float(np.mean([r['astar_ms'] for r in group if r['failed']])) if fails else None,
                    mean_turn_count=float(np.mean([r['path_90deg_turns'] for r in group if not r['failed']])) if successes else None,
                    median_path_m=float(np.median(lengths)) if lengths else None,
                    p95_path_m=float(np.percentile(lengths,95)) if lengths else None,
                    total_route_false_free_cells=sum(r['route_false_free_cells'] for r in group),
                    total_route_nodes=sum(r['route_nodes'] for r in group))
        summary.append(item)
    return summary


def paired_main_comparisons(rows, seed=2026, bootstrap=2000):
    """Paired McNemar and sequence-cluster bootstrap when sequence IDs exist.

    The cluster resampling preserves within-sequence dependence; if sequence_id
    is missing, reports episode bootstrap explicitly, NOT an independent-frame
    confidence interval masquerading as clustered uncertainty.
    """
    main=[r for r in rows if r['suite']=='main']
    lookup={(r['policy'],r['episode_id']):r for r in main}
    ids=list(dict.fromkeys(r['episode_id'] for r in main if r['policy']=='pred_astar'))
    if len(ids)!=len([r for r in main if r['policy']=='pred_astar']):
        raise ValueError('Duplicated main episodes')
    rng=np.random.default_rng(seed);out=[]
    groups=[lookup[('pred_astar',e)].get('sequence_id','') for e in ids]
    valid=all(str(x).strip() for x in groups)
    clusters=np.asarray(groups if valid else ids)
    unique=np.unique(clusters)
    cluster_indices=[np.flatnonzero(clusters==g) for g in unique]
    for primary,alt in [('pred_astar','pointwise'),('pred_astar','density_only'),
                        ('pred_astar','density'),('pred_astar','speed'),('density','speed')]:
        if not ids or any((alt,e) not in lookup or (primary,e) not in lookup for e in ids):continue
        before=np.asarray([lookup[(primary,e)]['safe_success'] for e in ids],dtype=int)
        after=np.asarray([lookup[(alt,e)]['safe_success'] for e in ids],dtype=int)
        delta=after-before
        if bootstrap and len(unique)>=2:
            boots=[]
            for _ in range(bootstrap):
                chosen=rng.integers(0,len(cluster_indices),size=len(cluster_indices))
                resampled=np.concatenate([cluster_indices[i] for i in chosen])
                boots.append(np.mean(delta[resampled]))
            lo,hi=np.percentile(boots,[2.5,97.5])
        else:lo=hi=np.nan
        discord=int(np.sum(before!=after))
        gains=int(np.sum((after==1)&(before==0)))
        out.append(dict(baseline=primary,method=alt,n=len(ids),
          bootstrap_unit='sequence' if valid else 'episode',n_clusters=len(unique),
          safe_success_improvement_pp=100*float(np.mean(delta)),
          ci_95_low_pp=100*float(lo),ci_95_high_pp=100*float(hi),
          improved_episodes=gains,worsened_episodes=discord-gains,
          mcnemar_exact_p=float(binomtest(gains,discord,.5).pvalue) if discord else 1.,
          note=('McNemar p does not adjust for sequence dependence' if valid and len(unique)>=2
                else 'Insufficient sequence clusters for CI' if valid else 'Sequence identifiers missing')))
    return out
