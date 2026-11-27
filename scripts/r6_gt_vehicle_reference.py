#!/usr/bin/env python3
"""Exact frozen R3 300-episode GT-occupancy lattice comparator for R5.

C01: validate three-seed shared GT labels and freeze inputs
C02: run ONE GT reference per episode via the UNMODIFIED R5 lattice_search
C03: pair with existing R5 rows, classify causes and export CSV/cluster CI

Only an oracle-assisted diagnostic. A failure under a finite motion lattice is
not a mathematical certificate of physical infeasibility.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload,run_lock
from radial_tiv.io import read_csv, atomic_csv, atomic_json, ensure_protocol, sha_file
from radial_tiv.benchmark import read_episodes, load_maps
from radial_tiv.geometry import project_occupancy
from radial_tiv.revision import geometry_from
from radial_tiv.r5_lattice import lattice_search, audit_poses, track_poses, LatticeSettings, FootprintMap
from radial_tiv.r6_analysis import classify, paired_cluster_bootstrap, VERSION

ROOT=Path(__file__).resolve().parents[1]

def parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--r5-settings',default='configs/r5_vehicle.json')
    p.add_argument('--multi-seed-root',required=True)
    p.add_argument('--primary-episodes',required=True)
    p.add_argument('--r5-results',required=True,help='R5_vehicle_boundary_v1 folder containing R5_per_episode_all.csv')
    p.add_argument('--out-root',required=True)
    p.add_argument('--phase',choices=['prepare','gt','compare','all'],default='all')
    p.add_argument('--limit',type=int,default=None,help='SMOKE ONLY: use a new out-root, results nonpublishable')
    return p.parse_args()

def require_paths(a):
    paths=sorted(Path(a.multi_seed_root).glob('seed_*/predictions'))
    if len(paths)!=3 and a.limit is None:
        raise RuntimeError('Full run requires exactly three source seeds; --limit only for smoke tests')
    if not paths:raise FileNotFoundError('No seed_*/predictions')
    for d in paths:
        if not (d/'_protocol.json').is_file():raise FileNotFoundError(d/'_protocol.json')
    eps=read_episodes(a.primary_episodes)
    if a.limit is None and len(eps)!=300:raise RuntimeError('Primary manifest must have exactly 300 episode rows')
    if len({e['frame_id'] for e in eps})!=len(eps):raise RuntimeError('Repeated frame in frozen manifest')
    if a.limit is not None:
        if a.limit<1:raise ValueError('limit must be positive')
        eps=eps[:a.limit]
    r5=Path(a.r5_results)
    if not (r5/'R5_per_episode_all.csv').is_file():raise FileNotFoundError(r5/'R5_per_episode_all.csv')
    if not (r5/'_protocol.json').is_file():raise FileNotFoundError(r5/'_protocol.json')
    return paths,eps,r5

def compare_gt(paths,eps,geom,out):
    manifest=[]
    for i,e in enumerate(eps):
        fid=e['frame_id'];first=None;hash_first=None
        for pd in paths:
            z=pd/(fid+'.npz')
            if not z.exists():raise FileNotFoundError(z)
            _,gt,_=load_maps(z)
            if first is None:
                first=gt;hash_first=hashlib.sha256(gt.tobytes()).hexdigest()
            elif not np.array_equal(first,gt):
                raise RuntimeError(f'GT label mismatch between seeds for frame {fid}; cannot compare')
        if not e.get('sequence_id'):raise RuntimeError(f'Missing episode sequence ID: {e["episode_id"]}')
        with np.load(paths[0]/(fid+'.npz'),allow_pickle=False) as src:
            if 'sequence_id' not in src.files or str(src['sequence_id'].item())!=str(e['sequence_id']):
                raise RuntimeError('Sequence mismatch between manifest and prediction: '+fid)
        manifest.append({'episode_id':e['episode_id'],'frame_id':fid,'sequence_id':e['sequence_id'],
                         'gt_occ_sha256':hash_first,'identical_across_seeds':1})
        if (i+1)%50==0:print('GT aligned',i+1,'/',len(eps),flush=True)
    atomic_csv(out/'R6_gt_alignment.csv',manifest)
    return manifest

def gt_one(e,source,geom,car,conf):
    _,gt,_=load_maps(source/(e['frame_id']+'.npz'))
    gt_cart,_=project_occupancy(gt,geom,'bilinear','occupied')
    blocked=gt_cart>=.5
    start=(float(e['start_x_m']),float(e['start_y_m']),float(e.get('start_yaw_rad') or 0.))
    goal=(float(e['goal_x_m']),float(e['goal_y_m']))
    checker=FootprintMap(blocked,geom,float(car['length_m']),float(car['width_m']))
    # 'invalid_start' is a protocol failure: cannot reinterpret as GT unreachable.
    if checker.hit(*start):raise RuntimeError('Frozen episode has invalid GT vehicle start: '+e['episode_id'])
    risk=np.zeros_like(gt_cart,dtype=np.float32)
    path,stats=lattice_search(blocked,risk,geom,start,goal,car,conf,lambda_risk=1.,car_margin_m=0.)
    audit=audit_poses(path,blocked,geom,car)
    tracking,_=track_poses(path,blocked,geom,car,float(car['tracking_speed_mps']),trace=False)
    fail=int(path is None)
    safe=int(not fail and not audit['footprint_label_hit'] and not tracking['tracker_collision']
             and tracking['tracker_reached'] and tracking['tracker_within_error'])
    return {'episode_id':e['episode_id'],'frame_id':e['frame_id'],'sequence_id':e['sequence_id'],
      'gt_planner_failed':fail,'gt_lattice_returned':1-fail,'gt_search_reason':stats['reason'],
      'gt_search_ms':stats['search_ms'],'gt_search_expansions':stats['expansions'],
      'gt_search_generated':stats['generated'],'gt_path_length_m':stats['distance_m'],
      'gt_footprint_label_hit':audit['footprint_label_hit'],
      'gt_tracker_collision':tracking['tracker_collision'],'gt_tracker_reached':tracking['tracker_reached'],
      'gt_tracker_within_error':tracking['tracker_within_error'],
      'gt_vehicle_safe_success':safe,
      'gt_reference_semantics':'GT lattice search under finite expansions; not proof of unreachable motion'}

def run_gt(out,eps,paths,geom,car,conf):
    dest=out/'gt_parts';dest.mkdir(parents=True,exist_ok=True)
    for i,e in enumerate(eps):
        f=dest/(e['episode_id']+'.csv')
        if f.exists():
            rows=read_csv(f)
            if len(rows)!=1 or rows[0].get('episode_id')!=e['episode_id'] or rows[0].get('frame_id')!=e['frame_id']:
                raise RuntimeError('Corrupted GT partial record: '+str(f))
            continue
        atomic_csv(f,[gt_one(e,paths[0],geom,car,conf)])
        if (i+1)%20==0:print('GT searched',i+1,'/',len(eps),flush=True)
    allgt=[read_csv(dest/(e['episode_id']+'.csv'))[0] for e in eps]
    atomic_csv(out/'R6_GT_vehicle_per_episode.csv',allgt)
    atomic_json(out/'checkpoint_02.json',{'GT_completed':True,'episodes':len(eps),
          'GT_success':sum(int(r['gt_lattice_returned']) for r in allgt),
          'GT_search_exhausted':sum(r['gt_search_reason']=='search_exhausted' for r in allgt),
          'GT_expansion_cap':sum(r['gt_search_reason']=='expansion_cap' for r in allgt)})
    return allgt

def verify_r5(meta,r5,settings,episodes,paths):
    if meta.get('r3_episode_sha')!=sha_file(episodes):
        raise RuntimeError('R5 used DIFFERENT R3 300 episodes; refuse comparison')
    if meta.get('r5_settings_sha')!=sha_file(settings):
        raise RuntimeError('R5 used DIFFERENT lattice/vehicle settings; refuse comparison')
    if meta.get('limit') is not None:
        raise RuntimeError('R5 results were generated in limit/smoke mode; not comparable')
    old_protos=meta.get('source_protocols')
    if old_protos is not None and old_protos!=[sha_file(p/'_protocol.json') for p in paths]:
        raise RuntimeError('R5 source prediction protocols differ from current R6 inputs')

def report(out,eps,paths,r5,settings,a,gt):
    allrows=read_csv(r5/'R5_per_episode_all.csv')
    primary=[r for r in allrows if r.get('scenario')=='primary']
    expected={e['episode_id']:e for e in eps};gtmap={r['episode_id']:r for r in gt}
    methods=[m['id'] for m in settings['methods']]
    seeds=[p.parent.name for p in paths]
    if a.limit is None and len(primary)!=len(eps)*len(seeds)*len(methods):
        raise RuntimeError('Missing R5 primary rows: use complete R5 report before R6')
    keyed={}
    for p in primary:
        key=(p['episode_id'],p['seed'],p['method'])
        if key in keyed:raise RuntimeError('Duplicate R5 episode/seed/method')
        if p['episode_id'] not in expected:raise RuntimeError('R5 episode not in frozen primary: '+p['episode_id'])
        ref=expected[p['episode_id']]
        if p['frame_id']!=ref['frame_id'] or p['sequence_id']!=ref['sequence_id']:
            raise RuntimeError('R5 endpoint frame/sequence disagreement for '+p['episode_id'])
        keyed[key]=p
    paired=[]
    for seed in seeds:
        for e in eps:
            g=gtmap[e['episode_id']]
            for method in methods:
                p=keyed.get((e['episode_id'],seed,method))
                if p is None:
                    if a.limit is None:raise RuntimeError('R5 missing episode row')
                    continue
                item={'seed':seed,'episode_id':e['episode_id'],'frame_id':e['frame_id'],
                      'sequence_id':e['sequence_id'],'method':method,
                      'gt_lattice_returned':g['gt_lattice_returned'],
                      'gt_search_reason':g['gt_search_reason'],
                      'gt_vehicle_safe_success':g['gt_vehicle_safe_success'],
                      'pred_planner_failed':p['planner_failed'],
                      'pred_vehicle_safe_success':p['vehicle_safe_success'],
                      'pred_failure_reason':p['failed_reason'],
                      'pred_reference_footprint_hit':p['reference_sampled_footprint_collision'],
                      'paired_outcome':classify(g,p),
                      'conditional_gt_returned':int(g['gt_lattice_returned'])}
                paired.append(item)
    if not paired:raise RuntimeError('No comparable R5 records')
    atomic_csv(out/'R6_GT_vs_R5_paired.csv',paired)
    bygroup=defaultdict(list)
    for r in paired:bygroup[(r['seed'],r['method'])].append(r)
    summaries=[];diff=[]
    for (seed,method),rr in sorted(bygroup.items()):
        positives=[r for r in rr if int(r['gt_lattice_returned'])]
        counts=Counter(r['paired_outcome'] for r in rr)
        summaries.append({'seed':seed,'method':method,'n_episodes':len(rr),
             'gt_lattice_return_n':len(positives),
             'gt_lattice_return_pct':100*len(positives)/len(rr),
             'pred_lattice_return_n':sum(1-int(r['pred_planner_failed']) for r in rr),
             'pred_failure_despite_gt_return_n':counts['pred_no_path_gt_lattice_returned'],
             'both_return_path_n':counts['both_return_path'],
             'both_no_path_n':counts['both_no_path'],
             'pred_returned_gt_no_path_n':counts['pred_returned_gt_lattice_no_path'],
             'pred_vehicle_safe_all_pct':100*np.mean([int(r['pred_vehicle_safe_success']) for r in rr]),
             'pred_vehicle_safe_given_gt_return_pct':100*np.mean([int(r['pred_vehicle_safe_success']) for r in positives]) if positives else None,
             'gt_vehicle_safe_pct':100*np.mean([int(r['gt_vehicle_safe_success']) for r in rr]),
             'note':'GT lattice finite search, not a proof of physical infeasibility'})
        b=paired_cluster_bootstrap(paired,method,seed,draws=int(settings.get('bootstrap_draws',2000)))
        if b:diff.append(b)
    atomic_csv(out/'R6_failure_decomposition.csv',summaries)
    atomic_csv(out/'R6_paired_sequence_bootstrap.csv',diff)
    atomic_csv(out/'R6_GT_by_sequence.csv',[{
          'sequence_id':seq,'n':len(group),
          'gt_lattice_return_n':sum(int(r['gt_lattice_returned']) for r in group),
          'gt_vehicle_safe_n':sum(int(r['gt_vehicle_safe_success']) for r in group),
          'gt_expansion_cap_n':sum(r['gt_search_reason']=='expansion_cap' for r in group),
          'gt_search_exhausted_n':sum(r['gt_search_reason']=='search_exhausted' for r in group)}
       for seq,group in sorted(groups_by_sequence(gt).items())])
    atomic_json(out/'checkpoint_03.json',{'paired_completed':True,'rows':len(paired),
        'expected':len(eps)*len(seeds)*len(methods) if a.limit is None else None,
        'all_complete':len(paired)==len(eps)*len(seeds)*len(methods)})

def groups_by_sequence(gt):
    groups=defaultdict(list)
    for r in gt:groups[r['sequence_id']].append(r)
    return groups

def main():
    a=parse();cfg=cfgload(a.config);settings=json.loads(Path(a.r5_settings).read_text(encoding='utf8'))
    paths,eps,r5=require_paths(a)
    meta=json.loads((r5/'_protocol.json').read_text(encoding='utf8'))
    verify_r5(meta,r5,a.r5_settings,a.primary_episodes,paths)
    out=Path(a.out_root)
    frozen={'version':VERSION,'primary_sha256':sha_file(a.primary_episodes),
        'r5_results_sha256':sha_file(r5/'R5_per_episode_all.csv'),
        'r5_settings_sha256':sha_file(a.r5_settings),'config_sha256':sha_file(a.config),
        'sources':{p.parent.name: {'protocol_sha256':sha_file(p/'_protocol.json'),
                 'episode_npz_sha256':{e['frame_id']:sha_file(p/(e['frame_id']+'.npz')) for e in eps}} for p in paths},
        'code_sha256':{name:sha_file(ROOT/name) for name in (
          'radial_tiv/r5_lattice.py','radial_tiv/geometry.py',
          'radial_tiv/r6_analysis.py','scripts/r6_gt_vehicle_reference.py')},
        'limit':a.limit,'r5_methods':[m['id'] for m in settings['methods']]}
    with run_lock(out):
        ensure_protocol(out,frozen)
        geom=geometry_from(cfg);car=settings['car'];conf=LatticeSettings(**settings['lattice'])
        alignfile=out/'R6_gt_alignment.csv'
        if a.phase in ('prepare','all','gt') or not alignfile.exists():
            compare_gt(paths,eps,geom,out)
        atomic_json(out/'checkpoint_01.json',{'validated':True,'n':len(eps),'n_seeds':len(paths),
               'same_GT_across_seeds':True,'primary_manifest_sha256':sha_file(a.primary_episodes)})
        if a.phase=='prepare':
            print('C01 complete',flush=True);return
        if a.phase in ('gt','all'):
            gt=run_gt(out,eps,paths,geom,car,conf)
            print('C02 complete',flush=True)
        else:
            f=out/'R6_GT_vehicle_per_episode.csv'
            if not f.exists():raise FileNotFoundError('Run --phase gt first: '+str(f))
            gt=read_csv(f)
        if a.phase in ('compare','all'):
            if len(gt)!=len(eps):raise RuntimeError('Incomplete GT reference CSV')
            report(out,eps,paths,r5,settings,a,gt)
            print('C03 complete',flush=True)

if __name__=='__main__':main()
