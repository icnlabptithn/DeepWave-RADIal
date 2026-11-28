#!/usr/bin/env python3
"""R7 reproducible frame-level spatial diagnostic (one specified lattice arm).

Re-runs the UNCHANGED R5 lattice on frozen endpoints. Keeps false-occupied/
false-free map disagreement separate from footprint and tracking results.
The cell-centre clearance is not a vehicle-body clearance certificate.
"""
from __future__ import annotations
import argparse,json,sys,math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload
from radial_tiv.io import read_csv,atomic_csv,atomic_json,ensure_protocol,sha_file
from radial_tiv.benchmark import read_episodes,load_maps
from radial_tiv.geometry import project_occupancy
from radial_tiv.revision import geometry_from
from radial_tiv.r5_lattice import lattice_search,LatticeSettings,FootprintMap,track_poses,audit_poses
VERSION='r7_spatial_audit_1'

def frame_diagnostic(ep,gt,pp,geom,car,conf,cost):
    gtmap,_=project_occupancy(gt,geom,'bilinear','occupied')
    predmap,_=project_occupancy(pp,geom,'bilinear','occupied')
    pb=predmap>=.5;gb=gtmap>=.5
    s=(float(ep['start_x_m']),float(ep['start_y_m']),float(ep.get('start_yaw_rad') or 0))
    g=(float(ep['goal_x_m']),float(ep['goal_y_m']))
    risk=predmap if cost=='pred_occ' else np.zeros_like(predmap)
    path,stats=lattice_search(pb,risk,geom,s,g,car,conf)
    start_pred=FootprintMap(pb,geom,car['length_m'],car['width_m']).hit(*s)
    start_gt=FootprintMap(gb,geom,car['length_m'],car['width_m']).hit(*s)
    x,y=geom.coords()
    near=np.hypot(x-s[0],y-s[1])<=3.0
    near_goal=np.hypot(x-g[0],y-g[1])<=3.0
    false_occ=pb & ~gb;false_free=~pb & gb
    dist_cells=distance_transform_edt(~gb)*geom.resolution
    path_true=[];path_pred=[];clearance=[];near_segment=[]
    if path:
        travelled=0.
        for i,p in enumerate(path):
            if i:travelled+=math.hypot(p[0]-path[i-1][0],p[1]-path[i-1][1])
            rr,cc=geom.to_cell(p[0],p[1]);path_true.append(bool(gb[rr,cc]));path_pred.append(bool(pb[rr,cc]));
            clearance.append(float(dist_cells[rr,cc]))
            if travelled<=5.:near_segment.append(int(gb[rr,cc]!=pb[rr,cc]))
    track,_=track_poses(path,gb,geom,car,float(car['tracking_speed_mps']))
    aud=audit_poses(path,gb,geom,car)
    return dict(returned=int(path is not None),search_reason=stats['reason'],search_expansions=stats['expansions'],
       path_length_m=stats['distance_m'],search_ms=stats['search_ms'],
       start_blocked_pred=int(start_pred),start_blocked_gt=int(start_gt),
       false_occupied_start=int(start_pred and not start_gt),
       false_occ_fraction=float(np.mean(false_occ)),false_free_fraction=float(np.mean(false_free)),
       false_occ_fraction_start_3m=float(np.mean(false_occ[near])),
       false_free_fraction_start_3m=float(np.mean(false_free[near])),
       false_occ_fraction_goal_3m=float(np.mean(false_occ[near_goal])),
       path_gt_center_occupied_fraction=float(np.mean(path_true)) if path_true else '',
       path_pred_center_occupied_fraction=float(np.mean(path_pred)) if path_pred else '',
       path_first_5m_mismatch_fraction=float(np.mean(near_segment)) if near_segment else '',
       path_gt_nearest_occupied_center_m_min=float(np.min(clearance)) if clearance else '',
       gt_sampled_footprint_hit=aud['footprint_label_hit'] if path else '',
       tracker_collision=track['tracker_collision'],tracker_reached=track['tracker_reached'],
       tracker_within_error=track['tracker_within_error'],
       vehicle_safe_success=int(path is not None and not aud['footprint_label_hit'] and not track['tracker_collision']
                                and track['tracker_reached'] and track['tracker_within_error']))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary-episodes',required=True);p.add_argument('--multi-seed-root',required=True)
    p.add_argument('--r6-2-results',required=True);p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--r5-settings',default='configs/r5_vehicle.json')
    p.add_argument('--heading-bins',type=int,choices=(32,64),default=32)
    p.add_argument('--cost',choices=('uniform','pred_occ'),default='pred_occ')
    p.add_argument('--out-root',required=True);p.add_argument('--limit',type=int,help='Smoke only; do NOT report')
    a=p.parse_args();eps=read_episodes(a.primary_episodes)
    if len(eps)!=300:raise RuntimeError('Requires frozen 300-episode set')
    seeds=sorted(Path(a.multi_seed_root).glob('seed_*/predictions'))
    if len(seeds)!=3:raise RuntimeError('Expected exactly 3 seed predictions')
    if a.limit:
        if not 1<=a.limit<300:raise RuntimeError('Smoke limit 1-299 only')
        eps=eps[:a.limit]
    settings=json.loads(Path(a.r5_settings).read_text());cf=dict(settings['lattice']);cf['heading_bins']=a.heading_bins
    conf=LatticeSettings(**cf);car=settings['car'];geom=geometry_from(cfgload(a.config))
    ref=read_csv(Path(a.r6_2_results)/'R6_2_per_episode.csv')
    old={(r['seed'],r['episode_id'],int(r['heading_bins']),r['map_source'],r['cost_source']):r for r in ref}
    proto={'version':VERSION,'episode_sha':sha_file(a.primary_episodes),'r6_2_sha':sha_file(Path(a.r6_2_results)/'R6_2_per_episode.csv'),
           'settings_sha':sha_file(a.r5_settings),'config_sha':sha_file(a.config),
           'heading_bins':a.heading_bins,'cost':a.cost,'limit':a.limit,
           'seeds':{p.parent.name:sha_file(p/'_protocol.json') for p in seeds},
           'prediction_sha':{p.parent.name:{e['frame_id']:sha_file(p/(e['frame_id']+'.npz')) for e in eps} for p in seeds},
           'code_sha':sha_file(__file__)}
    out=Path(a.out_root);ensure_protocol(out,proto);rows=[]
    for pd in seeds:
        for i,e in enumerate(eps):
            k=(pd.parent.name,e['episode_id'],a.heading_bins,'pred',a.cost)
            if k not in old:raise RuntimeError('No R6.2 replay comparator '+str(k))
            part=out/'parts'/pd.parent.name/(e['episode_id']+'.csv')
            if part.is_file():
                rr=read_csv(part)
                if len(rr)!=1 or rr[0]['frame_id']!=e['frame_id']:raise RuntimeError('Stale/corrupt part')
                r=rr[0]
            else:
                pp,gt,_=load_maps(pd/(e['frame_id']+'.npz'))
                r={**frame_diagnostic(e,gt,pp,geom,car,conf,a.cost),
                   'episode_id':e['episode_id'],'frame_id':e['frame_id'],'sequence_id':e['sequence_id'],'seed':pd.parent.name,
                   'heading_bins':a.heading_bins,'cost_source':a.cost}
                prev=old[k]
                for fld in ('search_reason','search_expansions','returned','vehicle_safe_success'):
                    if str(r[fld])!=str(prev[fld]):raise RuntimeError('Lattice replay differs from R6.2 at '+str(k)+' '+fld)
                if abs(float(r['path_length_m'])-float(prev['path_length_m']))>1e-5:
                    raise RuntimeError('Path length mismatch '+str(k))
                atomic_csv(part,[r])
            rows.append(r)
        print('R7 spatial',pd.parent.name,len(eps),'episodes',flush=True)
    atomic_csv(out/'R7_spatial_error_per_episode.csv',rows)
    summary=[]
    for seed in sorted(set(r['seed'] for r in rows)):
        rr=[r for r in rows if r['seed']==seed]
        d={'seed':seed,'n':len(rr)}
        for fld in ('false_occupied_start','false_occ_fraction','false_free_fraction',
                    'false_occ_fraction_start_3m','false_free_fraction_start_3m','returned','vehicle_safe_success'):
            d[fld+'_mean']=float(np.mean([float(r[fld]) for r in rr]))
        summary.append(d)
    atomic_csv(out/'R7_spatial_error_by_seed.csv',summary)
    atomic_json(out/'checkpoint_R7_02.json',{'status':'SMOKE_ONLY' if a.limit else 'PASS','n':len(rows),
               'r6_2_replay_verified':True,'notes':'cell-centre metrics do not establish footprint-level clearance'})
if __name__=='__main__':main()
