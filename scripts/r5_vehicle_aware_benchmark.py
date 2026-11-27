#!/usr/bin/env python3
"""R5 vehicle-aware mapping-interface follow-up for the November 2026 T-IV reviews.

C01 freeze GT-based boundary-exposure set (R4 data-informed, exploratory).
C02 run same manifests/endpoint/vehicle-aware planner on all seeds/interfaces.
C03 aggregate, paired sequence cluster CI, process audit.
Original R3 and R4 results remain unchanged.
"""
from __future__ import annotations
import sys
import argparse
import json
import hashlib
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload, run_lock
from radial_tiv.io import atomic_csv, atomic_json, sha_file, read_csv, ensure_protocol
from radial_tiv.benchmark import read_episodes,load_maps
from radial_tiv.revision import geometry_from
from radial_tiv.geometry import project_occupancy
from radial_tiv.planning import risk_field,clearance_risk
from radial_tiv.r5_boundary import prepare as prepare_boundary
from radial_tiv.r5_plot import save_figure
from radial_tiv.r5_lattice import (LatticeSettings,lattice_search,audit_poses,track_poses,FootprintMap)

ROOT=Path(__file__).resolve().parents[1]

def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--r5-settings',default='configs/r5_vehicle.json')
    p.add_argument('--multi-seed-root',required=True,help='seed_0000/predictions/*.npz ...')
    p.add_argument('--primary-episodes',required=True,help='FROZEN R3 episodes.csv')
    p.add_argument('--out-root',required=True,help='NEW empty output directory')
    p.add_argument('--phase',choices=['prepare','evaluate','report','all'],default='all')
    p.add_argument('--no-boundary',action='store_true',help='Primary-only diagnostic, separate output directory')
    p.add_argument('--limit',type=int,default=None,help='TEST ONLY: first N episodes of each set; not reportable')
    return p.parse_args()

def predictions(root):
    ps=sorted(Path(root).glob('seed_*/predictions'))
    if not ps:raise FileNotFoundError('No seed_*/predictions directories under '+str(root))
    inventory=[]
    for path in ps:
        if not (path/'_protocol.json').exists():raise FileNotFoundError(path/'_protocol.json')
        ids={p.stem for p in path.glob('*.npz')}
        if not ids:raise FileNotFoundError(str(path)+' has no prediction *.npz')
        inventory.append(ids)
    if any(ids!=inventory[0] for ids in inventory):raise RuntimeError('Seeds do not share frame IDs')
    return ps,inventory[0]

def input_digest(paths,ids):
    # file SHA256 ensures no reused rows across changed prediction content
    h=hashlib.sha256()
    for p in paths:
        for fid in sorted(ids):
            f=p/(fid+'.npz')
            if not f.exists():raise FileNotFoundError(f)
            st=f.stat()
            h.update(f'{f.resolve()}|{st.st_size}|{sha_file(f)}\n'.encode())
    return h.hexdigest()

def verify_manifest(path,reference,geom,car,known):
    eps=read_episodes(path);seen=set()
    for e in eps:
        if e['frame_id'] not in known:raise RuntimeError('Frame missing '+e['frame_id'])
        if e['frame_id'] in seen:raise RuntimeError('Repeated frame in manifest')
        seen.add(e['frame_id'])
        _,gt,_=load_maps(reference/(e['frame_id']+'.npz'))
        gt_cart,_=project_occupancy(gt,geom,'bilinear','occupied')
        yaw=float(e.get('start_yaw_rad') or 0)
        if FootprintMap(gt_cart>=.5,geom,car['length_m'],car['width_m']).hit(
                 e['start_x_m'],e['start_y_m'],yaw):
            raise RuntimeError('Ground-truth start pose invalid: '+e['episode_id'])
    return eps

def run_condition(e,gt,pred,geom,car,settings,method,searchcfg,trace=False):
    tic=time.perf_counter()
    proj=method['projection'];p,_=project_occupancy(pred,geom,proj,'occupied')
    projection_ms=(time.perf_counter()-tic)*1000
    threshold=float(method.get('threshold',settings['occupancy_threshold']))
    blocked=p>=threshold
    policy=method['policy']
    if policy=='uniform':risk=np.zeros_like(p)
    elif policy=='pointwise':risk=risk_field(p,blocked,mode='pointwise')
    elif policy=='density':risk=risk_field(p,blocked,mode='density',alpha=1.,beta=1.,window=5)
    elif policy=='clearance':risk=clearance_risk(blocked,geom.resolution,decay_m=.8)
    else:raise ValueError('Invalid policy '+policy)
    start=(e['start_x_m'],e['start_y_m'],float(e.get('start_yaw_rad') or 0.))
    goal=(e['goal_x_m'],e['goal_y_m'])
    route,stats=lattice_search(blocked,risk,geom,start,goal,car,searchcfg,
          float(settings['lambda_risk']),float(method['extra_margin_m']))
    gt_cart,_=project_occupancy(gt,geom,'bilinear','occupied');gt_blocked=gt_cart>=.5
    geomcheck=audit_poses(route,gt_blocked,geom,car)
    track,tracking_trace=track_poses(route,gt_blocked,geom,car,float(car['tracking_speed_mps']),trace=trace)
    fail=int(route is None)
    # These are distinct failure mechanisms. Do NOT interpret as probabilities of road accidents.
    safe=int(not fail and not geomcheck['footprint_label_hit'] and not track['tracker_collision']
             and track['tracker_reached'] and track['tracker_within_error'])
    if fail:reason=stats['reason']
    elif geomcheck['footprint_label_hit']:reason='GT_sampled_footprint_hit'
    elif track['tracker_collision']:reason='GT_tracker_footprint_hit'
    elif not track['tracker_reached']:reason='tracker_not_reached'
    elif not track['tracker_within_error']:reason='tracking_error_limit'
    else:reason='vehicle_safe_success'
    return dict(episode_id=e['episode_id'],frame_id=e['frame_id'],sequence_id=e.get('sequence_id',''),
         method=method['id'],projection=proj,policy=policy,threshold=threshold,extra_margin_m=method['extra_margin_m'],
         difficulty=e.get('difficulty',''),scene_type=e.get('scene_type',''),
         endpoint_protocol=e.get('endpoint_protocol',''),start_yaw_rad=start[2],
         planner_failed=fail,failed_reason=reason,vehicle_safe_success=safe,
         reference_sampled_footprint_collision=geomcheck['footprint_label_hit'],
         tracker_collision=track['tracker_collision'],tracker_reached=track['tracker_reached'],
         tracker_within_error=track['tracker_within_error'],
         tracker_max_error_m=track['tracker_max_error_m'],
         tracker_steer_saturation_steps=track['tracker_steer_saturation_steps'],
         goal_error_m=(float(np.hypot(route[-1][0]-goal[0],route[-1][1]-goal[1])) if route else None),
         n_reference_poses=geomcheck['pose_count'],
         point_path_length_m=stats['distance_m'],search_expansions=stats['expansions'],
         search_generated=stats['generated'],search_ms=stats['search_ms'],
         projection_ms=projection_ms,goal_tolerance_m=searchcfg.goal_tolerance_m),route,tracking_trace

def complete_parts(folder, episodes,method_ids):
    for e in episodes:
        f=folder/'episode_parts'/(e['episode_id']+'.csv')
        if not f.exists():return False
        rows=read_csv(f)
        if len(rows)!=len(method_ids) or {r['method'] for r in rows}!=set(method_ids):return False
    return True

def evaluate_set(out,set_name,manifest,paths,settings,geom,car,searchcfg,limit):
    episodes=read_episodes(manifest)
    if limit:episodes=episodes[:int(limit)]
    methods=settings['methods'];ids=[m['id'] for m in methods]
    if len(set(ids))!=len(ids):raise RuntimeError('Duplicate method IDs')
    for pred_dir in paths:
        seed=pred_dir.parent.name;dest=out/set_name/seed
        ensure_protocol(dest,dict(manifest_sha256=sha_file(manifest),pred_sha256=sha_file(pred_dir/'_protocol.json'),
           seed=seed,config=settings,limit=limit,source_path=str(pred_dir.resolve()),
           model_code_sha=sha_file(ROOT/'radial_tiv/r5_lattice.py'),
           geometry_code_sha=sha_file(ROOT/'radial_tiv/geometry.py')))
        partdir=dest/'episode_parts';partdir.mkdir(parents=True,exist_ok=True)
        for idx,e in enumerate(episodes):
            f=partdir/(e['episode_id']+'.csv')
            if f.exists():
                rows=read_csv(f)
                if len(rows)==len(ids) and {r['method'] for r in rows}==set(ids) and (
                        idx>=int(settings['trace_first_n']) or (dest/'traces'/f"{e['episode_id']}__{ids[0]}.csv").exists()):
                    continue
                raise RuntimeError('Incomplete/corrupt CSV: '+str(f))
            pred,gt,_=load_maps(pred_dir/(e['frame_id']+'.npz'))
            rows=[]
            for method in methods:
                want_trace=idx<int(settings['trace_first_n'])
                row,route,tracker_trace=run_condition(e,gt,pred,geom,car,settings,method,searchcfg,trace=want_trace)
                rows.append(row)
                if want_trace:
                    tdir=dest/'traces';tdir.mkdir(exist_ok=True)
                    reference_rows=[dict(phase='reference',pose_idx=k,x_m=x,y_m=y,yaw_rad=yaw)
                                    for k,(x,y,yaw) in enumerate(route or [])]
                    tracker_rows=[dict(phase='tracking',pose_idx=k,x_m=r['x_m'],y_m=r['y_m'],
                                       yaw_rad=r['yaw_rad'],error_m=r['error_m'],
                                       gt_footprint_collision=r['gt_footprint_collision'])
                                  for k,r in enumerate(tracker_trace)]
                    atomic_csv(tdir/(e['episode_id']+'__'+method['id']+'.csv'),reference_rows+tracker_rows,
                               fields=['phase','pose_idx','x_m','y_m','yaw_rad','error_m','gt_footprint_collision'])
                    fig=dest/'figures'/(e['episode_id']+'__'+method['id']+'.png')
                    if not fig.exists():
                        gt_map,_=project_occupancy(gt,geom,'bilinear','occupied')
                        pred_map,_=project_occupancy(pred,geom,method['projection'],'occupied')
                        save_figure(fig,geom,gt_map,pred_map,e,method['id'],route,tracker_trace,car,row['failed_reason'])
            atomic_csv(f,rows)
            if idx%25==0:print(f'{set_name}/{seed}: {idx+1}/{len(episodes)} complete',flush=True)
        all_rows=[]
        for e in episodes:all_rows.extend(read_csv(partdir/(e['episode_id']+'.csv')))
        atomic_csv(dest/'per_episode.csv',all_rows)
        atomic_json(dest/'checkpoint_02.json',dict(completed=True,n_episodes=len(episodes),
                 n_conditions=len(methods),rows=len(all_rows),manifest_sha256=sha_file(manifest)))

def summarize_group(rows):
    n=len(rows)
    def mean(col):
        vals=[float(r[col]) for r in rows if r.get(col,'') not in ('',None,'None')]
        return float(np.mean(vals)) if vals else None
    return dict(n=n,planner_failure_n=sum(int(r['planner_failed']) for r in rows),
        reference_footprint_hit_n=sum(int(r['reference_sampled_footprint_collision']) for r in rows if r['reference_sampled_footprint_collision'] not in ('',None,'None')),
        tracker_collision_n=sum(int(r['tracker_collision']) for r in rows),
        vehicle_safe_n=sum(int(r['vehicle_safe_success']) for r in rows),
        planner_failure_pct=100*mean('planner_failed'),vehicle_safe_pct=100*mean('vehicle_safe_success'),
        footprint_label_hit_pct=100*mean('reference_sampled_footprint_collision') if any(r.get('reference_sampled_footprint_collision') not in ('',None,'None') for r in rows) else None,
        mean_path_length_m=mean('point_path_length_m'),mean_search_ms=mean('search_ms'),
        mean_expansions=mean('search_expansions'),mean_projection_ms=mean('projection_ms'),
        n_expansion_cap=sum(r['failed_reason']=='expansion_cap' for r in rows))

def report(out,sets,paths,settings,limit):
    means=[];all_results=[];paired=[];rng=np.random.default_rng(int(settings['bootstrap_seed']))
    nboots=int(settings['bootstrap_draws']);base='bilinear_astar_vehicle'
    for set_name in sets:
        for pred_dir in paths:
            seed=pred_dir.parent.name;dest=out/set_name/seed
            if not (dest/'per_episode.csv').exists():raise RuntimeError('Run --phase evaluate before report: '+str(dest))
            rows=read_csv(dest/'per_episode.csv')
            nids=len({r['episode_id'] for r in rows});expect=nids*len(settings['methods'])
            if len(rows)!=expect:raise RuntimeError('Results incomplete in '+str(dest))
            bymethod=defaultdict(list)
            for r in rows:bymethod[r['method']].append(r)
            for method,group in bymethod.items():
                summary=dict(scenario=set_name,seed=seed,method=method,**summarize_group(group))
                means.append(summary)
            # paired, *clustered by sequence*; not independent per-frame CIs
            lookup={(r['method'],r['episode_id']):r for r in rows}
            base_rows=bymethod[base]
            for method in bymethod:
                if method==base:continue
                paired_ids=[r['episode_id'] for r in base_rows]
                deltas=np.asarray([int(lookup[(method,e)]['vehicle_safe_success'])-
                         int(lookup[(base,e)]['vehicle_safe_success']) for e in paired_ids])
                clusters=np.asarray([lookup[(base,e)]['sequence_id'] for e in paired_ids])
                if not np.all(clusters!=''):raise RuntimeError('Missing sequence_id for cluster CI')
                distinct=sorted(set(clusters));indices=[np.flatnonzero(clusters==c) for c in distinct]
                boot=[]
                if len(distinct)>=2:
                    for _ in range(nboots):
                        sel=rng.integers(0,len(indices),size=len(indices))
                        boot.append(100*np.mean(deltas[np.concatenate([indices[i] for i in sel])]))
                    lo,hi=np.percentile(boot,[2.5,97.5])
                else:lo=hi=float('nan')
                paired.append(dict(scenario=set_name,seed=seed,baseline=base,method=method,n=len(deltas),
                    n_sequence_clusters=len(distinct),delta_vehicle_safe_pp=100*np.mean(deltas),
                    ci95_low_pp=lo,ci95_high_pp=hi,
                    gains=int(np.sum(deltas==1)),losses=int(np.sum(deltas==-1)),
                    bootstrap_unit='sequence',caution='only 4 test sequences; exploratory CI'))
            all_results.extend(dict(scenario=set_name,seed=seed,**r) for r in rows)
    atomic_csv(out/'R5_per_episode_all.csv',all_results)
    atomic_csv(out/'R5_summary_by_seed.csv',means)
    byseq=defaultdict(list);bydiff=defaultdict(list)
    for r in all_results:
        byseq[(r['scenario'],r['seed'],r['method'],r['sequence_id'])].append(r)
        if str(r.get('difficulty','')).strip():
            bydiff[(r['scenario'],r['seed'],r['method'],r['difficulty'])].append(r)
    atomic_csv(out/'R5_summary_by_sequence.csv',[
        dict(scenario=a,seed=b,method=c,sequence_id=d,**summarize_group(group))
        for (a,b,c,d),group in sorted(byseq.items())])
    atomic_csv(out/'R5_summary_by_difficulty.csv',[
        dict(scenario=a,seed=b,method=c,difficulty=d,**summarize_group(group))
        for (a,b,c,d),group in sorted(bydiff.items())])
    atomic_csv(out/'R5_paired_sequence_bootstrap.csv',paired)
    groups=defaultdict(list)
    for r in means:groups[(r['scenario'],r['method'])].append(r)
    pooled=[]
    for (scenario,method),group in sorted(groups.items()):
        columns=('vehicle_safe_pct','planner_failure_pct','footprint_label_hit_pct','mean_search_ms',
                 'mean_expansions','mean_path_length_m')
        rec=dict(scenario=scenario,method=method,n_seeds=len(group),n_per_seed=group[0]['n'])
        for col in columns:
            vals=[float(r[col]) for r in group if r.get(col) is not None]
            rec[col+'_mean']=float(np.mean(vals)) if vals else None
            rec[col+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>=2 else None
        pooled.append(rec)
    atomic_csv(out/'R5_multiseed_mean_sd.csv',pooled)
    audits=[]
    for scen in sets:
        for pred in paths:
            seed=pred.parent.name;rows=[r for r in all_results if r['scenario']==scen and r['seed']==seed]
            n_episodes=len(set(r['episode_id'] for r in rows))
            audits.append(dict(scenario=scen,seed=seed,n_episodes=n_episodes,n_rows=len(rows),
                               expected=n_episodes*len(settings['methods']),
                               duplicate_pairs=len(rows)-len(set((r['episode_id'],r['method']) for r in rows)),
                               result='PASS' if len(rows)==n_episodes*len(settings['methods']) and
                                len(rows)==len(set((r['episode_id'],r['method']) for r in rows)) else 'FAIL'))
    atomic_csv(out/'R5_audit.csv',audits)
    atomic_json(out/'checkpoint_03.json',dict(completed=True,rows=len(all_results),n_seeds=len(paths),
         n_scenarios=len(sets),all_pass=all(r['result']=='PASS' for r in audits)))
    files=[p for p in out.rglob('*') if p.is_file() and p.name!='R5_output_sha256.csv' and '.partial' not in p.name]
    atomic_csv(out/'R5_output_sha256.csv',[
         dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=sha_file(p)) for p in sorted(files)])

def main():
    args=arguments();cfg=cfgload(args.config)
    settings=json.loads(Path(args.r5_settings).read_text(encoding='utf-8'))
    methodids=[m['id'] for m in settings['methods']]
    if len(methodids)!=len(set(methodids)):raise ValueError('Duplicate methods')
    paths,known=predictions(args.multi_seed_root)
    if args.limit is None and len(paths)<3:
        raise RuntimeError('Full submission analysis requires at least 3 seeds; use --limit for a smoke test')
    primary=Path(args.primary_episodes)
    if not primary.exists():raise FileNotFoundError(primary)
    geom=geometry_from(cfg);car=settings['car'];conf=LatticeSettings(**settings['lattice'])
    out=Path(args.out_root)
    source_codes=[ROOT/'radial_tiv'/x for x in ('r5_lattice.py','r5_boundary.py','r5_plot.py','r4_vehicle.py',
                                                  'geometry.py','planning.py','benchmark.py','episode_generation.py')]
    base_protocol=dict(protocol='R5_vehicle_aware_interface_followup',config_sha=sha_file(args.config),
          r5_settings_sha=sha_file(args.r5_settings),r3_episode_sha=sha_file(primary),
          source_sha={p.name:sha_file(p) for p in source_codes},runner_sha=sha_file(__file__),
          paths=[str(p.resolve()) for p in paths],
          source_protocols=[sha_file(p/'_protocol.json') for p in paths],
          inventory_sha=input_digest(paths,known),limit=args.limit,no_boundary=args.no_boundary,
          research_note='Post-R4 boundary set is exploratory and GT-oracle-selected; original R3/R4 immutable')
    with run_lock(out):
        ensure_protocol(out,base_protocol)
        eps=verify_manifest(primary,paths[0],geom,car,known)
        if args.limit is None and len(eps)!=300:
            raise RuntimeError(f'Frozen R3 manifest must have 300 episodes, got {len(eps)}')
        print('C01 verified frozen primary manifest:',len(eps),flush=True)
        boundary=out/'boundary_episodes.csv'
        if not args.no_boundary:
            if not boundary.exists():
                if args.phase in ('prepare','all'):
                    print('C01 selecting GT-only boundary subset; exploratory',flush=True)
                    prepare_boundary(cfg,paths[0],primary,boundary,settings['boundary_selection'])
                else:raise FileNotFoundError('Run --phase prepare first: '+str(boundary))
            candidates=verify_manifest(boundary,paths[0],geom,car,known)
            if args.limit is None and len(candidates)!=int(settings['boundary_selection']['n']):
                raise RuntimeError('Boundary manifest count changed; create a new run directory')
            if any(x['frame_id'] in {e['frame_id'] for e in eps} for x in candidates):
                raise RuntimeError('Primary and boundary frames overlap')
            print('C01 boundary manifest frozen:',len(candidates),flush=True)
        atomic_json(out/'checkpoint_01.json',dict(completed=True,primary=len(eps),
           boundary=None if args.no_boundary else len(candidates),
           selection_caveat='Exploratory R4-informed; no independent holdout'))
        if args.phase=='prepare':return
        names=['primary']+([] if args.no_boundary else ['boundary'])
        if args.phase in ('evaluate','all'):
            for name in names:
                manifest=primary if name=='primary' else boundary
                print('C02 evaluating',name,flush=True)
                evaluate_set(out,name,manifest,paths,settings,geom,car,conf,args.limit)
        if args.phase in ('report','all'):
            report(out,names,paths,settings,args.limit)
            print('C03 report complete:',out,flush=True)

if __name__=='__main__':main()
