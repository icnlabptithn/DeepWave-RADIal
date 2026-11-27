#!/usr/bin/env python3
"""R4: independent SAT/swept/vehicle benchmark plus GT-preregistered hard set.

All methods, seeds and runs share identical manifests. NO retraining is needed.
Interrupted jobs resume from atomic per-episode CSVs; immutable provenance is
checked before reusing any result. See README.md (stage R4).
"""
from __future__ import annotations
import argparse
import sys
import json
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload,run_lock
from radial_tiv.io import ensure_protocol,atomic_csv,atomic_json,read_csv,sha_file,sha_data
from radial_tiv.benchmark import read_episodes,load_maps,make_conditions,evaluate_episodes
from radial_tiv.geometry import project_occupancy
from radial_tiv.revision import geometry_from
from radial_tiv.vehicle import vehicle_config
from radial_tiv.r4_vehicle import exact_rectangle_grid_hit,path_vehicle_audit,pure_pursuit_exact,classify_outcome,VERSION
from radial_tiv.r4_hard import create_hard_manifest,check_settings,VERSION as HARD_VERSION
from radial_tiv.r4_plot import plot_trace_case

ROOT=Path(__file__).resolve().parents[1]

def argparser():
    ap=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,description=__doc__)
    ap.add_argument('--config',default='configs/paper.yaml')
    ap.add_argument('--multi-seed-root',help='seed_0000/predictions/*.npz, ...')
    ap.add_argument('--prediction-dirs',nargs='+',help='Alternative to multi-seed-root')
    ap.add_argument('--primary-episodes',required=True,help='FROZEN R3 episodes.csv; never regenerated or overwritten')
    ap.add_argument('--hard-settings',default='configs/r4_hard.json',help='Predeclared settings. Freeze before seeing R4 results.')
    ap.add_argument('--out-root',required=True,help='NEW R4 directory, not an R3 directory')
    ap.add_argument('--phase',choices=['prepare','audit','report','all'],default='all')
    ap.add_argument('--assumed-speed',type=float,default=10.,help='Explicit constant speed assumption (NOT recorded)')
    ap.add_argument('--tracking-speed',type=float,default=3.)
    ap.add_argument('--trace-first',type=int,default=2,help='Trace first N (not cherry-picked) episodes per set, seed and method')
    ap.add_argument('--no-hard',action='store_true',help='Primary-only diagnostic; NOT the requested hard test')
    return ap.parse_args()

def inputs(args):
    if bool(args.multi_seed_root)==bool(args.prediction_dirs):raise ValueError('Exactly one prediction source is required')
    paths=(sorted(Path(args.multi_seed_root).glob('seed_*/predictions')) if args.multi_seed_root else
           [Path(p) for p in args.prediction_dirs])
    if not paths:raise ValueError('No prediction directories')
    names=[]; inventories=[]
    for p in paths:
        if not (p/'_protocol.json').is_file():raise FileNotFoundError(p/'_protocol.json')
        f={x.stem for x in p.glob('*.npz')}
        if not f:raise ValueError(str(p)+' has no prediction NPZ; the submitted ZIP contains only CSV!')
        names.append(p.parent.name if p.name=='predictions' else p.name)
        inventories.append(f)
    if len(set(names))!=len(names):raise ValueError('Duplicate seed name')
    if any(f!=inventories[0] for f in inventories[1:]):raise ValueError('Seeds have incompatible frame inventories')
    return paths,names,inventories[0]

def conditions(cfg):
    catalog=make_conditions(inflation_radius_m=cfg['ablations'].get('inflation_radius_m',1.0))
    keep={('main','bilinear','pred_astar'),('main','bilinear','pointwise'),
          ('main','bilinear','density'),('main','bilinear','speed'),
          ('projection','nearest','density'),('projection','max_overlap_bound','density'),
          ('inflation','bilinear','hard_inflation'),('inflation','bilinear','clearance')}
    selected=[c for c in catalog if (c['suite'],c['projection'],c['policy']) in keep]
    if len(selected)!=len(keep):raise RuntimeError('R3 condition catalog changed; update R4 configuration')
    return selected

def scenario_validate(manifest, reference_path, geom, car, reference_frame_ids=None):
    eps=read_episodes(manifest)
    frames=set();invalid=[]
    for e in eps:
        if e['frame_id'] in frames:invalid.append((e['episode_id'],'duplicate frame'))
        frames.add(e['frame_id'])
        if reference_frame_ids is not None and e['frame_id'] not in reference_frame_ids:
            invalid.append((e['episode_id'],'frame missing in source'))
            continue
        _,gt,_=load_maps(reference_path/f"{e['frame_id']}.npz")
        m,_=project_occupancy(gt,geom,'bilinear','occupied')
        hit,oob,_=exact_rectangle_grid_hit(m>=.5,geom,
                 e['start_x_m'],e['start_y_m'],float(e.get('start_yaw_rad',0.) or 0.),
                 car['length_m'],car['width_m'])
        if hit:invalid.append((e['episode_id'],f'initial footprint invalid (oob={oob})'))
    if invalid:raise RuntimeError('Invalid frozen manifest (first 10): '+repr(invalid[:10]))
    return eps

def fingerprint(paths,episodes,hard_settings_path):
    # Fast, audit-friendly stat inventory; per-file metadata catches unexpected changes.
    # _protocol.json pins preprocessing/checkpoint provenance.
    ids=sorted({e['frame_id'] for e in episodes})
    digest=hashlib.sha256()
    for p in paths:
        for fid in ids:
            f=p/(fid+'.npz')
            if not f.is_file():raise FileNotFoundError(f)
            stat=f.stat()
            digest.update(f'{p.resolve()}|{fid}|{stat.st_size}|{stat.st_mtime_ns}\n'.encode())
    return digest.hexdigest()

def audit_one_set(out, label, manifest, paths, names, cfg, car, cond, assumed_speed,trace_first):
    geom=geometry_from(cfg);eps=read_episodes(manifest)
    ids={f'{c["suite"]}|{c["projection"]}|{c["policy"]}' for c in cond}
    metadata={'manifest_sha256':sha_file(manifest),'scenario':label,'conditions':cond,
              'vehicle':car,'tracking_speed_mps':car['tracking_speed_mps'],
              'reference_provenance':[sha_file(p/'_protocol.json') for p in paths],
              'r4_geometry_sha256':sha_file(ROOT/'radial_tiv/r4_vehicle.py'),
              'r4_hard_sha256':sha_file(ROOT/'radial_tiv/r4_hard.py'),
              'r3_benchmark_sha256':sha_file(ROOT/'radial_tiv/benchmark.py'),
              'r3_vehicle_sha256':sha_file(ROOT/'radial_tiv/vehicle.py'),
              'r4_plot_sha256':sha_file(ROOT/'radial_tiv/r4_plot.py'),
              'input_inventory_fast_digest':fingerprint(paths,eps,None),
              'assumed_speed_mps':assumed_speed,
              'note':'Reference raw prediction NPZs remain outside the bundle; requires dataset/checkpoint provenance.'}
    ensure_protocol(out/label,metadata)
    for pred,seed in zip(paths,names):
        dest=out/label/seed
        ensure_protocol(dest,dict(metadata,seed=seed,prediction_source=str(pred.resolve())))
        parts=dest/'episode_parts';parts.mkdir(parents=True,exist_ok=True)
        traces=dest/'traces';traces.mkdir(parents=True,exist_ok=True)
        for i,e in enumerate(eps):
            part=parts/(e['episode_id']+'.csv')
            do_trace=i<trace_first
            trace_path=traces/(e['episode_id']+'.csv')
            if part.exists() and (not do_trace or trace_path.exists()):
                check=read_csv(part)
                if len(check)==len(cond) and {r['condition_id'] for r in check}==ids:
                    continue
                raise RuntimeError(f'Incomplete/corrupt R4 episode CSV: {part}; examine instead of mixing runs')
            outcomes=evaluate_episodes([e],pred,geom,cond,endpoint_mode='fixed',
                       fixed_speed_mps=assumed_speed,return_paths=True)
            _,gt,_=load_maps(pred/(e['frame_id']+'.npz'))
            m,_=project_occupancy(gt,geom,'bilinear','occupied');blocked=m>=.5
            yaw=float(e.get('start_yaw_rad',0.) or 0.)
            start_hit,start_oob,_=exact_rectangle_grid_hit(blocked,geom,
                     e['start_x_m'],e['start_y_m'],yaw,car['length_m'],car['width_m'])
            if start_hit:raise RuntimeError(f'Frozen {label} episode {e["episode_id"]} has invalid start')
            rows=[];trajectory=[]
            for result in outcomes:
                cells=result.pop('path_cells');cid=f"{result['suite']}|{result['projection']}|{result['policy']}"
                st=path_vehicle_audit(cells,blocked,geom,car,initial_yaw=yaw)
                track,trace=(pure_pursuit_exact(cells,blocked,geom,car,initial_yaw=yaw,trace=True)
                             if do_trace else (pure_pursuit_exact(cells,blocked,geom,car,initial_yaw=yaw),[]))
                outcome=classify_outcome(result['failed'],start_hit,st,track)
                item=dict(episode_id=e['episode_id'],frame_id=e['frame_id'],
                  sequence_id=e.get('sequence_id',''),scenario=label,condition_id=cid,
                  suite=result['suite'],projection=result['projection'],policy=result['policy'],
                  initial_pose_valid=int(not start_hit),initial_pose_oob=int(start_oob),
                  point_path_collision=result['collision'],planner_failed=result['failed'],
                  planner_failure_reason=result['reason'],point_safe_success=result['safe_success'],
                  point_path_length_m=result['path_length_m'],point_path_turns=result['path_90deg_turns'],
                  vehicle_safe_success=int(outcome=='vehicle_safe_success'),vehicle_failure_reason=outcome,
                  **st,**track)
                rows.append(item)
                if do_trace and result['suite']=='main' and result['policy'] in ('pred_astar','density'):
                    figfile=dest/'figures'/(e['episode_id']+'_'+result['policy']+'.png')
                    if not figfile.exists():
                        pred_occ,_,_=load_maps(pred/(e['frame_id']+'.npz'))
                        pred_map,_=project_occupancy(pred_occ,geom,'bilinear','occupied')
                        plot_trace_case(figfile,geom,blocked,pred_map,e,result['policy'],
                                        cells,trace,car,item)
                for step in trace:trajectory.append(dict(episode_id=e['episode_id'],condition_id=cid,
                                                         scenario=label,seed=seed,**step))
            # Crash recovery: trace/episode saved independently via same-filesystem atomic rename.
            atomic_csv(part,rows)
            if do_trace:atomic_csv(trace_path,trajectory)
            if (i+1)%10==0 or i+1==len(eps):print(f'{label} {seed}: {i+1}/{len(eps)}',flush=True)
        combined=[]
        for e in eps:combined.extend(read_csv(parts/(e['episode_id']+'.csv')))
        atomic_csv(dest/'vehicle_R4_per_episode.csv',combined)
        summary=[]
        for c in cond:
            cid=f'{c["suite"]}|{c["projection"]}|{c["policy"]}'
            group=[r for r in combined if r['condition_id']==cid]
            counts=Counter(r['vehicle_failure_reason'] for r in group)
            returned=[r for r in group if r['planner_failed']=='0']
            v=lambda k:sum(int(r[k]) for r in returned if r.get(k,'') not in ('',None))
            n=len(group)
            summary.append(dict(scenario=label,seed=seed,condition_id=cid,n=n,
                point_safe_success_pct=100*sum(int(r['point_safe_success']) for r in group)/n,
                vehicle_safe_success_pct=100*counts['vehicle_safe_success']/n,
                planner_failure_n=counts['planner_failure'],
                static_waypoint_collision_n=counts['static_waypoint_collision'],
                static_interpolation_collision_n=counts['static_interpolation_collision'],
                static_swept_collision_n=(counts['static_waypoint_collision']+counts['static_interpolation_collision']),
                tracker_collision_n=counts['tracker_collision'],tracker_timeout_n=counts['tracker_timeout_or_unreached'],
                tracking_error_limit_n=counts['tracking_error_limit'],
                raster_waypoint_collision_n=v('r3_raster_waypoint_hit'),
                exact_waypoint_collision_n=v('exact_waypoint_hit'),
                exact_swept_collision_n=v('exact_swept_hit'),
                raster_exact_disagreement_n=v('r3_vs_exact_waypoint_disagree'),
                raster_only_n=sum(1 for r in returned if r['r3_raster_waypoint_hit']=='1' and r['exact_waypoint_hit']=='0'),
                exact_only_n=sum(1 for r in returned if r['r3_raster_waypoint_hit']=='0' and r['exact_waypoint_hit']=='1'),
                raster_both_n=sum(1 for r in returned if r['r3_raster_waypoint_hit']=='1' and r['exact_waypoint_hit']=='1'),
                vehicle_success_among_returned_pct=100*counts['vehicle_safe_success']/len(returned) if returned else None,
                exact_swept_collision_among_returned_pct=100*v('exact_swept_hit')/len(returned) if returned else None,
                tracker_collision_all_n=v('tracker_exact_collision'),
                tracker_reached_n=v('tracker_reached'),
                tracker_saturation_steps=sum(int(r['tracker_steer_saturation_steps']) for r in returned)))
        atomic_csv(dest/'vehicle_R4_summary.csv',summary)
        atomic_json(dest/('checkpoint_02_'+label+'.json'),dict(completed=True,episodes=len(eps),
                 n_conditions=len(cond),manifest_sha256=sha_file(manifest),
                 result_sha256=sha_file(dest/'vehicle_R4_per_episode.csv')))

def aggregate(out,labels,names):
    rows=[];all_ep=[]
    for label in labels:
        for seed in names:
            base=out/label/seed
            if not (base/('checkpoint_02_'+label+'.json')).exists():raise RuntimeError(f'Missing checkpoint {base}')
            rows+=read_csv(base/'vehicle_R4_summary.csv')
            all_ep+=read_csv(base/'vehicle_R4_per_episode.csv')
    atomic_csv(out/'all_seed_summaries.csv',rows)
    means=[]
    keys=sorted({(r['scenario'],r['condition_id']) for r in rows})
    for scenario,cid in keys:
        group=[r for r in rows if (r['scenario'],r['condition_id'])==(scenario,cid)]
        item=dict(scenario=scenario,condition_id=cid,n_seeds=len(group))
        for key in ('point_safe_success_pct','vehicle_safe_success_pct','raster_waypoint_collision_n',
                    'exact_waypoint_collision_n','exact_swept_collision_n','tracker_collision_all_n',
                    'raster_exact_disagreement_n'):
            nums=[float(r[key]) for r in group]
            item[key+'_mean']=float(np.mean(nums));item[key+'_sd']=float(np.std(nums,ddof=1)) if len(nums)>1 else 0.
        means.append(item)
    atomic_csv(out/'all_seed_mean_sd.csv',means)
    # Paired method deltas by episode, not comparing independent population totals.
    comps=[]
    for label in labels:
        for seed in names:
            sub=read_csv(out/label/seed/'vehicle_R4_per_episode.csv')
            by={}
            for r in sub:by.setdefault(r['episode_id'],{})[r['condition_id']]=r
            comparisons=[
                ('main|bilinear|pred_astar','main|bilinear|pointwise'),
                ('main|bilinear|pred_astar','main|bilinear|density'),
                ('main|bilinear|pointwise','main|bilinear|density'),
                ('main|bilinear|density','main|bilinear|speed'),
                ('main|bilinear|density','projection|nearest|density'),
                ('main|bilinear|density','projection|max_overlap_bound|density'),
                ('main|bilinear|density','inflation|bilinear|hard_inflation'),
                ('main|bilinear|density','inflation|bilinear|clearance'),
            ]
            for base,compared in comparisons:
                x=[];seqs=[]
                for e,rr in by.items():
                    if base not in rr or compared not in rr:raise RuntimeError('Missing paired condition')
                    x.append(int(rr[compared]['vehicle_safe_success'])-int(rr[base]['vehicle_safe_success']))
                    seqs.append(rr[base]['sequence_id'])
                arr=np.asarray(x,dtype=float)
                # Hierarchical bootstrap over SEQUENCES then within-sequence episodes.
                # Small number of independent sequences -> wide CI; report count.
                unique=sorted(set(seqs));rng=np.random.default_rng(81227)
                groups={s:arr[np.array(seqs)==s] for s in unique}
                bootstrap=[]
                for _ in range(1000):
                    sample=rng.choice(unique,size=len(unique),replace=True)
                    vals=np.concatenate([rng.choice(groups[s],size=len(groups[s]),replace=True) for s in sample])
                    bootstrap.append(float(np.mean(vals)))
                comps.append(dict(scenario=label,seed=seed,baseline=base,comparison=compared,
                    n=len(x),n_sequences=len(unique),improved_n=int(sum(arr>0)),worsened_n=int(sum(arr<0)),
                    paired_delta_pp=float(100*np.mean(arr)),
                    cluster_bootstrap_lower_pp=float(100*np.quantile(bootstrap,.025)),
                    cluster_bootstrap_upper_pp=float(100*np.quantile(bootstrap,.975))))
    atomic_csv(out/'paired_vehicle_differences.csv',comps)
    atomic_json(out/'checkpoint_03_aggregate.json',dict(completed=True,scenarios=labels,seeds=names,
        disclaimer='Static off-line GT path diagnostic; no actual driving or population-level safety inference.'))
    # Human-checkable report inventory: hash every finished output, excluding
    # this self-referential manifest. Stable across restart with identical inputs.
    files=sorted(f for f in out.rglob('*') if f.is_file() and
                 f.name not in ('R4_output_manifest.csv','.run.lock') and
                 '.partial' not in f.name)
    atomic_csv(out/'R4_output_manifest.csv',[
        dict(relative_path=str(f.relative_to(out)),bytes=f.stat().st_size,sha256=sha_file(f)) for f in files])

def main():
    a=argparser();cfg=cfgload(a.config)
    paths,names,frames=inputs(a)
    primary=Path(a.primary_episodes)
    if not primary.is_file():raise FileNotFoundError(primary)
    hard_settings=json.loads(Path(a.hard_settings).read_text(encoding='utf8'))
    hard_settings=check_settings(hard_settings)
    out=Path(a.out_root)
    car=vehicle_config();car['tracking_speed_mps']=a.tracking_speed
    # Make all components of the output protocol immutable across resumes.
    pool_catalog=sha_data([[(f.name,f.stat().st_size,f.stat().st_mtime_ns)
                for f in sorted(p.glob('*.npz'))] for p in paths])
    protocol=dict(pipeline='r4_prespecified_vehicle_sat_hard',pool_inventory=pool_catalog,code_sha=sha_file(__file__),
        vehicle_sha=sha_file(ROOT/'radial_tiv/r4_vehicle.py'),hard_sha=sha_file(ROOT/'radial_tiv/r4_hard.py'),
        plot_sha=sha_file(ROOT/'radial_tiv/r4_plot.py'),
        benchmark_sha=sha_file(ROOT/'radial_tiv/benchmark.py'),geometry_sha=sha_file(ROOT/'radial_tiv/geometry.py'),
        cfg_sha=sha_data(cfg),primary_sha=sha_file(primary),hard_conf=hard_settings,
        selection_policy=HARD_VERSION,geometry_policy=VERSION,
        prediction_paths=[str(p.resolve()) for p in paths],
        prediction_protocol_sha=[sha_file(p/'_protocol.json') for p in paths],
        names=names,assumed_speed=a.assumed_speed,tracking_speed=a.tracking_speed,
        trace_first=a.trace_first,no_hard=a.no_hard)
    with run_lock(out):
        ensure_protocol(out,protocol)
        geom=geometry_from(cfg)
        scenario_validate(primary,paths[0],geom,car,frames)
        hard=out/'hard_episodes.csv'
        if not a.no_hard and not hard.exists():
            print('CHECKPOINT 01 creating frozen hard-set using GT geometry only',flush=True)
            create_hard_manifest(cfg,paths[0],primary,hard,hard_settings,assumed_speed=a.assumed_speed)
        labels=['primary']+([] if a.no_hard else ['hard'])
        if not a.no_hard:
            scenario_validate(hard,paths[0],geom,car,frames)
            pids={e['frame_id'] for e in read_episodes(primary)}
            if any(e['frame_id'] in pids for e in read_episodes(hard)):
                raise RuntimeError('Hard set overlaps primary frame IDs')
        atomic_json(out/'checkpoint_01_manifests.json',dict(completed=True,
            primary_sha=sha_file(primary),hard_sha=sha_file(hard) if not a.no_hard else None,
            hard_predeclared=hard_settings,selection_uses_only_GT=True))
        if a.phase=='prepare':
            print('C01 manifests complete; no evaluation run',flush=True);return
        if a.phase in ('all','audit'):
            for label in labels:
                manifest=primary if label=='primary' else hard
                print('R4 AUDIT',label,'N=',len(read_episodes(manifest)),flush=True)
                audit_one_set(out,label,manifest,paths,names,cfg,car,conditions(cfg),a.assumed_speed,a.trace_first)
        if a.phase in ('all','report'):
            aggregate(out,labels,names)
            print('CHECKPOINT 03: tables and paired differences exported',flush=True)
    print('Complete:',out,flush=True)

if __name__=='__main__':main()
