#!/usr/bin/env python3
"""R3 locked, restartable shared-manifest evaluation; reuses all model predictions.

Example:
  python scripts/r3_rebenchmark.py --config configs/paper.yaml \
    --multi-seed-root /data/results/multiseed --out-root /data/results/R3 \
    --n 300 --assumed-speed 10
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radial_tiv.io import ensure_protocol, atomic_csv,atomic_json,sha_file,sha_data,read_csv
from radial_tiv.episode_generation import generate,EPISODE_POLICY_VERSION,settings_from
from radial_tiv.benchmark import read_episodes,load_maps
from radial_tiv.revision import revision_benchmark
from radial_tiv.vehicle import vehicle_audit,vehicle_config,footprint_intersects
from radial_tiv.geometry import project_occupancy
from radial_tiv.revision import geometry_from
from deepwave_revision import cfgload,run_lock


def args_parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--multi-seed-root',default=None,help='Folder with seed_0000/predictions, seed_0001/predictions, etc.')
    p.add_argument('--prediction-dirs',nargs='+',default=None,help='Alternatively, explicit directories of NPZ predictions')
    p.add_argument('--out-root',required=True,help='NEW independent R3 output (do not overwrite R2 results)')
    p.add_argument('--n',type=int,default=300)
    p.add_argument('--selection-seed',type=int,default=2026,help='Shared, independent of model training seeds')
    p.add_argument('--assumed-speed',type=float,default=None,help='Only if measured speed not available; never call it recorded')
    p.add_argument('--suites',nargs='+',default=['main','projection','inflation','outside_policy','threshold','lambda'],
                   choices=['main','projection','inflation','outside_policy','threshold','lambda','speed_cost_only'])
    p.add_argument('--skip-vehicle',action='store_true')
    p.add_argument('--only-episodes',action='store_true',help='Generate/check 300 episodes, stop before benchmark')
    p.add_argument('--vehicle-tracking-speed',type=float,default=3.)
    p.add_argument('--endpoint-mode',choices=['fixed','pred'],default='fixed',help='Primary is FIXED endpoints; pred relocation diagnostic only')
    return p.parse_args()


def get_predictions(args):
    if bool(args.multi_seed_root)==bool(args.prediction_dirs):
        raise ValueError('Supply exactly one of --multi-seed-root and --prediction-dirs')
    if args.multi_seed_root:
        paths=sorted(Path(args.multi_seed_root).glob('seed_*/predictions'))
    else:paths=[Path(s) for s in args.prediction_dirs]
    if not paths:raise FileNotFoundError('No seed predictions directories found')
    names=[p.parent.name if p.name=='predictions' else p.name for p in paths]
    if len(set(names))!=len(names):raise ValueError('Duplicate seed name')
    inventories=[]
    for p in paths:
        if not (p/'_protocol.json').is_file():raise ValueError(f'{p}: missing _protocol.json')
        files={f.stem for f in p.glob('*.npz')}
        if not files:raise ValueError(f'{p}: no NPZ predictions; ZIP result does not contain the raw predictions!')
        inventories.append(files)
    if any(s!=inventories[0] for s in inventories[1:]):
        raise ValueError('Different frame ID sets across seeds. Re-run prediction cache before benchmarking.')
    return paths,names,inventories[0]


def validate_episode_manifest(episodes_csv, prediction_dirs, cfg):
    eps=read_episodes(episodes_csv)
    geom=geometry_from(cfg);car=vehicle_config()
    car.update({'length_m':float(settings_from(cfg)['vehicle_length_m']),
                'width_m':float(settings_from(cfg)['vehicle_width_m'])})
    violations=[];seqs=set();frames=set()
    for e in eps:
        if e['frame_id'] in frames:violations.append(f"duplicate frame {e['frame_id']}")
        frames.add(e['frame_id']);seqs.add(e.get('sequence_id',''))
        if str(e.get('endpoint_protocol',''))!='GT_connected_vehicle_footprint_valid_no_relocation':
            violations.append(f"{e['episode_id']}: wrong endpoint_protocol")
        if e.get('fallback_endpoints','') not in ('0',0):
            violations.append(f"{e['episode_id']}: fallback found")
        if e.get('start_yaw_rad','') not in ('0.0','0',0,0.):
            violations.append(f"{e['episode_id']}: unexpected start yaw")
        for fld in ('start_relocation_m','goal_relocation_m'):
            if fld in e and abs(float(e[fld]))>1e-8:
                violations.append(f"{e['episode_id']}: nonzero {fld}")
        path=Path(prediction_dirs[0])/f"{e['frame_id']}.npz"
        _,gt,_=load_maps(path)
        gt_cart,_=project_occupancy(gt,geom,'bilinear','occupied')
        blocked=gt_cart>=.5
        for which in ('start','goal'):
            pos=(e[f'{which}_x_m'],e[f'{which}_y_m'])
            hit,oob=footprint_intersects(blocked,geom,*pos,0.,car['length_m'],car['width_m'])
            if hit:violations.append(f"{e['episode_id']}: invalid {which} vehicle footprint (oob={oob})")
        if e['start_x_m']>=e['goal_x_m']:
            violations.append(f"{e['episode_id']}: start not before goal")
    if len(seqs)<2:violations.append('Insufficient independent sequences')
    if violations:raise RuntimeError('Episode validation failed:\n'+'\n'.join(violations[:20]))
    # Check that real GT arrays are aligned across independent seed inference outputs.
    for d in prediction_dirs[1:]:
        for e in eps:
            _,gt,_=load_maps(Path(d)/f"{e['frame_id']}.npz")
            _,reference,_=load_maps(Path(prediction_dirs[0])/f"{e['frame_id']}.npz")
            if not np.array_equal(gt,reference):
                raise RuntimeError(f'GT map mismatch across seeds for {e["frame_id"]}: {d}')
    return eps


def aggregate(results,out):
    rows=[]
    for name,bench in results:
        for r in read_csv(bench/'table_II_new.csv'):
            rows.append(dict(seed=name,**r))
    atomic_csv(out/'table_II_by_seed.csv',rows)
    groups={}
    for r in rows:groups.setdefault(r['policy'],[]).append(r)
    table=[]
    for pol,records in sorted(groups.items()):
        item={'policy':pol,'n_seeds':len(records)}
        for k in ['collision_all_pct','failure_pct','collision_conditional_pct','safe_success_pct','mean_path_length_m']:
            vals=[float(t[k]) for t in records if t.get(k,'') not in ('',None)]
            item[k+'_mean']=float(np.mean(vals)) if vals else None
            item[k+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
            item[k+'_min']=min(vals) if vals else None
            item[k+'_max']=max(vals) if vals else None
        table.append(item)
    atomic_csv(out/'table_II_multiseed_mean_sd.csv',table)
    return rows,table


def aggregate_vehicle(results,out,mode):
    records=[]
    for name,_ in results:
        file=out/name/'vehicle'/mode/'vehicle_summary.csv'
        if not file.exists():raise RuntimeError(f'Missing vehicle summary for {name}: {file}')
        for r in read_csv(file):records.append(dict(seed=name,**r))
    atomic_csv(out/'vehicle_by_seed.csv',records)
    variants=sorted({r['condition_id'] for r in records})
    table=[]
    for var in variants:
        group=[r for r in records if r['condition_id']==var]
        item={'condition_id':var,'n_seeds':len(group),'suite':group[0]['suite'],
              'projection':group[0]['projection'],'policy':group[0]['policy']}
        for key in ('initial_pose_valid_n','returned','static_footprint_collisions',
                    'tracker_reached','tracker_footprint_collisions',
                    'vehicle_safe_success_pct','tracker_max_error_m_mean'):
            vals=[float(r[key]) for r in group if r.get(key,'') not in ('',None)]
            item[key+'_mean']=float(np.mean(vals)) if vals else None
            item[key+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        table.append(item)
    atomic_csv(out/'vehicle_multiseed_mean_sd.csv',table)
    return table


def main():
    args=args_parse()
    cfg=cfgload(args.config)
    paths,names,inventory=get_predictions(args)
    if args.n>len(inventory):raise ValueError(f'Only {len(inventory)} available unique frames')
    out=Path(args.out_root)
    protocol={'pipeline':'R3_fixed_shared_GT_vehicle_valid',
      'config_sha':sha_data(cfg),'config':cfg,
      'seed_pred_paths':[str(p.resolve()) for p in paths],
      'seed_pred_protocol_sha':[sha_file(p/'_protocol.json') for p in paths],
      'seed_names':names,'n':args.n,'selection_seed':args.selection_seed,
      'assumed_speed_mps':args.assumed_speed,'endpoint_mode':args.endpoint_mode,
      'suites':args.suites,'vehicle_audit':not args.skip_vehicle,
      'vehicle_tracking_speed':args.vehicle_tracking_speed,
      'selection_policy':EPISODE_POLICY_VERSION,'selection_settings':settings_from(cfg),
      'script_sha':sha_file(__file__),
      'episode_generator_sha':sha_file(Path(__file__).parents[1]/'radial_tiv/episode_generation.py')}
    with run_lock(out):
        ensure_protocol(out,protocol)
        epsfile=out/'episodes.csv'
        if not epsfile.exists():
            generate(cfg,paths[0],epsfile,n=args.n,seed=args.selection_seed,assumed_speed=args.assumed_speed)
        report=json.loads((out/'episodes.json').read_text())
        if report.get('n_selected')!=args.n or report.get('policy_version')!=EPISODE_POLICY_VERSION:
            raise RuntimeError('Stale episode generator; use NEW out-root')
        eps=validate_episode_manifest(epsfile,paths,cfg)
        distribution=[]
        groups={}
        for e in eps:
            key=(e.get('sequence_id',''),str(e.get('difficulty','')))
            groups.setdefault(key,[]).append(e)
        for (seq,difficulty),grp in sorted(groups.items()):
            distances=[float(x['start_goal_distance_m']) for x in grp]
            distribution.append({'sequence_id':seq,'difficulty':difficulty,'n':len(grp),
               'mean_start_goal_m':float(np.mean(distances)),
               'min_start_goal_m':min(distances),'max_start_goal_m':max(distances)})
        atomic_csv(out/'episode_distribution.csv',distribution)
        atomic_json(out/'checkpoint_01_episode_validation.json',{
            'completed':True,'n':len(eps),'manifest_sha256':sha_file(epsfile),
            'selection_report':report})
        print('CHECKPOINT 01: validated',len(eps),'GT vehicle-valid episodes; shared over',len(paths),'seeds',flush=True)
        if args.only_episodes:return
        seed_results=[]
        for path,name in zip(paths,names):
            directory=out/name
            bench=directory/'benchmark'/args.endpoint_mode
            print('BENCHMARK',name,'->',bench,flush=True)
            revision_benchmark(cfg,path,epsfile,bench,endpoint_mode=args.endpoint_mode,
                assumed_speed=args.assumed_speed,suites=args.suites)
            seed_results.append((name,bench))
            atomic_json(directory/'checkpoint_02_benchmark.json',{
                'completed':True,'manifest_sha256':sha_file(epsfile),
                'table_II_sha256':sha_file(bench/'table_II_new.csv')})
            if not args.skip_vehicle:
                vehicle=directory/'vehicle'/args.endpoint_mode
                vehicle_audit(cfg,path,epsfile,vehicle,
                    endpoint_mode=args.endpoint_mode,assumed_speed=args.assumed_speed,
                    car={'length_m':float(settings_from(cfg)['vehicle_length_m']),
                         'width_m':float(settings_from(cfg)['vehicle_width_m'])},
                    tracking_speed_mps=args.vehicle_tracking_speed)
                atomic_json(directory/'checkpoint_03_vehicle.json',{
                    'completed':True,'manifest_sha256':sha_file(epsfile),
                    'summary_sha256':sha_file(vehicle/'vehicle_summary.csv')})
                print('CHECKPOINT 03: vehicle-audit',name,flush=True)
        rows,table=aggregate(seed_results,out)
        if not args.skip_vehicle:
            aggregate_vehicle(seed_results,out,args.endpoint_mode)
        # Primary protocol: no relocation, common frames and endpoints across seeds.
        counts=[len(read_csv(bench/'table_II_new.csv')) for _,bench in seed_results]
        audit={'completed':True,'n_seeds':len(paths),'n_episodes':len(eps),
            'paired_manifest_sha256':sha_file(epsfile),
            'per_seed_condition_counts':counts,
            'claim_scope':'Static GT-validated oracle-assisted diagnostic; not closed-loop vehicle safety',
            'avoid_single_seed_reporting':True}
        atomic_json(out/'checkpoint_04_complete.json',audit)
        print('CHECKPOINT 04: multiseed aggregate',out/'table_II_multiseed_mean_sd.csv',flush=True)

if __name__=='__main__':main()
