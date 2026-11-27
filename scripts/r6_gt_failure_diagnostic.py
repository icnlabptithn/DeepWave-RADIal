#!/usr/bin/env python3
"""R6.1: investigate GT-lattice failures WITHOUT changing the frozen R6 baseline.

triage: use EXISTING R6 CSV only; no raw radar / prediction NPZ required.
rerun: evaluate fixed, disclosed lattice-sensitivity variants ONLY on R6 GT failures.

A path recovered after changing state resolution, primitive length, or search
cost indicates a finite-search dependence; it is not independent validation
of perception or a certificate of physically feasible driving.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import json, sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload, run_lock
from radial_tiv.io import (read_csv, atomic_csv, atomic_json,
                           ensure_protocol, sha_file)
from radial_tiv.benchmark import read_episodes, load_maps
from radial_tiv.geometry import project_occupancy
from radial_tiv.revision import geometry_from
from radial_tiv.r5_lattice import (FootprintMap, LatticeSettings, lattice_search,
                                    audit_poses, track_poses)

VERSION='r6_gt_failure_diagnostic_1'
ROOT=Path(__file__).resolve().parents[1]
BASELINE_METHOD='bilinear_occ_vehicle'


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--r6-results',required=True,help='Folder with R6_GT_vehicle_per_episode.csv and R6_GT_vs_R5_paired.csv')
    p.add_argument('--out-root',required=True)
    p.add_argument('--phase',choices=['triage','rerun','all'],default='all')
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--r5-settings',default='configs/r5_vehicle.json')
    p.add_argument('--primary-episodes',help='Frozen R3 manifest with exactly 300 episodes (for rerun)')
    p.add_argument('--multi-seed-root',help='R5 seed_####/predictions root (for rerun)')
    p.add_argument('--limit',type=int,help='Smoke test only; use separate output root')
    return p.parse_args(argv)


def prior_rows(r6_dir):
    a=Path(r6_dir)/'R6_GT_vehicle_per_episode.csv'
    b=Path(r6_dir)/'R6_GT_vs_R5_paired.csv'
    for p in (a,b):
        if not p.is_file():raise FileNotFoundError(p)
    gt=read_csv(a)
    if len(set(r['episode_id'] for r in gt))!=len(gt):raise RuntimeError('Duplicate GT episode IDs')
    paired=read_csv(b)
    keyed=set()
    for r in paired:
        k=(r['episode_id'],r['seed'],r['method'])
        if k in keyed:raise RuntimeError('Duplicate GT/R5 pairing: '+str(k))
        keyed.add(k)
    g_failed=[r for r in gt if int(r['gt_planner_failed'])==1]
    if not g_failed:raise RuntimeError('No GT-lattice failures in prior R6 results')
    for r in g_failed:
        if r['gt_search_reason'] in ('success','predicted_invalid_start'):
            raise RuntimeError('Unexpected GT failure reason: '+r['episode_id'])
    return gt,g_failed,paired


def build_triage(g_failed,paired):
    byep=defaultdict(list)
    for r in paired:
        if r['method']==BASELINE_METHOD:byep[r['episode_id']].append(r)
    rows=[];details=[]
    for g in g_failed:
        epi=g['episode_id'];match=sorted(byep[epi],key=lambda r:r['seed'])
        if not match:raise RuntimeError('Missing R5 comparison for '+epi)
        details.extend([{
            'episode_id':epi, 'frame_id':g['frame_id'], 'sequence_id':g['sequence_id'],
            'seed':r['seed'],'method':BASELINE_METHOD,
            'pred_lattice_returned':1-int(r['pred_planner_failed']),
            'pred_vehicle_safe_success':int(r['pred_vehicle_safe_success']),
            'pred_failure_reason':r['pred_failure_reason'],
            'gt_search_reason':g['gt_search_reason']
        } for r in match])
        rows.append({'episode_id':epi,'frame_id':g['frame_id'],'sequence_id':g['sequence_id'],
                     'gt_search_reason':g['gt_search_reason'],
                     'gt_search_expansions':int(g['gt_search_expansions']),
                     'gt_search_generated':int(g['gt_search_generated']),
                     'pred_n_seed':len(match),
                     'pred_returned_n':sum(1-int(r['pred_planner_failed']) for r in match),
                     'pred_vehicle_safe_n':sum(int(r['pred_vehicle_safe_success']) for r in match),
                     'pred_no_path_n':sum(int(r['pred_planner_failed']) for r in match)})
    counts=Counter(r['sequence_id'] for r in rows)
    summary=[{'measure':'n_gt_lattice_failures','count':len(rows)},
             {'measure':'n_unique_sequences','count':len(counts)},
             {'measure':'n_pred_returned_over_seed_pairs','count':sum(r['pred_returned_n'] for r in rows)},
             {'measure':'n_pred_vehicle_safe_over_seed_pairs','count':sum(r['pred_vehicle_safe_n'] for r in rows)}]
    summary.extend([{'measure':'sequence:'+k,'count':v} for k,v in sorted(counts.items())])
    return rows,details,summary


def run_triage(out,a,g_failed,paired):
    folder=out/'triage'
    proto={'version':VERSION,'gt_csv_sha':sha_file(Path(a.r6_results)/'R6_GT_vehicle_per_episode.csv'),
           'paired_csv_sha':sha_file(Path(a.r6_results)/'R6_GT_vs_R5_paired.csv'),
           'selected_method':BASELINE_METHOD,'source_code_sha':sha_file(__file__)}
    with run_lock(folder):
        ensure_protocol(folder,proto)
        rows,details,summary=build_triage(g_failed,paired)
        atomic_csv(folder/'R6_GT_failure_triage.csv',rows)
        atomic_csv(folder/'R6_GT_failure_counterexamples.csv',details)
        atomic_csv(folder/'R6_GT_failure_triage_summary.csv',summary)
        atomic_json(folder/'checkpoint_triage.json',{'complete':True,'n_gt_failure':len(rows),
                    'pred_returned_seed_pairs':sum(r['pred_returned_n'] for r in rows)})
    print('TRIAGE DONE: GT failures',len(rows),'->',folder,flush=True)


def diagnostic_variants(conf):
    """Predeclared stress tests; original settings always preserved in the main R6."""
    return [
      ('exact_replay',conf),
      ('finer_xy_only',replace(conf,xy_bin_m=conf.xy_bin_m/2)),
      ('finer_heading_only',replace(conf,heading_bins=conf.heading_bins*2)),
      ('shorter_primitive_only',replace(conf,primitive_length_m=conf.primitive_length_m/2,
                   collision_step_m=min(conf.collision_step_m,conf.primitive_length_m/2))),
      ('combined_refinement',replace(conf,xy_bin_m=conf.xy_bin_m/2,
                   heading_bins=conf.heading_bins*2,
                   primitive_length_m=conf.primitive_length_m/2,
                   collision_step_m=min(conf.collision_step_m,conf.primitive_length_m/2))),
    ]


def run_trial(ep, source, geom, car, conf, variant, risk_source=None):
    pred,gt,_=load_maps(source/(ep['frame_id']+'.npz'))
    gt_map,_=project_occupancy(gt,geom,'bilinear','occupied')
    blocked=gt_map>=.5
    st=(float(ep['start_x_m']),float(ep['start_y_m']),float(ep.get('start_yaw_rad') or 0))
    goal=(float(ep['goal_x_m']),float(ep['goal_y_m']))
    if FootprintMap(blocked,geom,car['length_m'],car['width_m']).hit(*st):
        raise RuntimeError('GT-invalid start in frozen episode '+ep['episode_id'])
    if risk_source is not None:
        p,_,_=load_maps(risk_source/(ep['frame_id']+'.npz'))
        risk,_=project_occupancy(p,geom,'bilinear','occupied')
    else:
        risk=np.zeros_like(gt_map,dtype=np.float32)
    path,stats=lattice_search(blocked,risk,geom,st,goal,car,conf,
                              lambda_risk=1.,car_margin_m=0.)
    audit=audit_poses(path,blocked,geom,car)
    tracking,_=track_poses(path,blocked,geom,car,float(car['tracking_speed_mps']),trace=False)
    safe=int(path is not None and not audit['footprint_label_hit'] and
             not tracking['tracker_collision'] and tracking['tracker_reached']
             and tracking['tracker_within_error'])
    return {'episode_id':ep['episode_id'],'frame_id':ep['frame_id'],
      'sequence_id':ep['sequence_id'],'variant':variant,
      'seed':(risk_source.parent.name if risk_source is not None else 'GT_only'),
      'returned':int(path is not None),'reason':stats['reason'],
      'expansions':int(stats['expansions']),'generated':int(stats['generated']),
      'search_ms':float(stats['search_ms']),'path_length_m':stats['distance_m'],
      'footprint_label_hit':audit['footprint_label_hit'],
      'tracker_collision':tracking['tracker_collision'],
      'tracker_reached':tracking['tracker_reached'],
      'tracker_within_error':tracking['tracker_within_error'],
      'vehicle_safe_success':safe,
      'interpretation':'finite-lattice sensitivity, NOT physical reachability certificate'}


def run_rerun(out,a,g_failed):
    if not a.primary_episodes or not a.multi_seed_root:
        raise ValueError('--phase rerun/all requires --primary-episodes and --multi-seed-root')
    manifest=read_episodes(a.primary_episodes)
    original={e['episode_id']:e for e in manifest}
    if len(manifest)!=300:raise RuntimeError('R6 rerun requires exactly the original 300 episode manifest')
    if len({e['frame_id'] for e in manifest})!=300:
        raise RuntimeError('Frozen R3 300 manifest must contain 300 distinct frame IDs')
    original_protocol=Path(a.r6_results)/'_protocol.json'
    if original_protocol.is_file():
        prev=json.loads(original_protocol.read_text(encoding='utf8'))
        if prev.get('primary_sha256') and prev['primary_sha256']!=sha_file(a.primary_episodes):
            raise RuntimeError('R3 manifest SHA differs from that used by the original R6 GT reference')
    for g in g_failed:
        e=original.get(g['episode_id'])
        if e is None or e['frame_id']!=g['frame_id'] or e['sequence_id']!=g['sequence_id']:
            raise RuntimeError('GT failures do not match frozen R3 episode list: '+g['episode_id'])
    sources=sorted(Path(a.multi_seed_root).glob('seed_*/predictions'))
    if len(sources)!=3:raise RuntimeError('Expected exactly 3 R5 seed prediction caches')
    for src in sources:
        if not (src/'_protocol.json').is_file():raise FileNotFoundError(src/'_protocol.json')
    cfg=cfgload(a.config)
    geom=geometry_from(cfg)
    settings=json.loads(Path(a.r5_settings).read_text(encoding='utf8'))
    car=settings['car'];conf=LatticeSettings(**settings['lattice'])
    variants=diagnostic_variants(conf)
    failures=g_failed[:a.limit] if a.limit else g_failed
    if a.limit is not None and not (0<a.limit<=len(g_failed)):
        raise ValueError('limit must be between 1 and the number of GT failures')
    # R6 previously checked all-seed GT equality; repeat for the selected failed episodes.
    for g in failures:
        fid=g['frame_id'];base=None
        for src in sources:
            z=src/(fid+'.npz')
            if not z.is_file():raise FileNotFoundError(z)
            _,gt,_=load_maps(z)
            if base is None:base=gt
            elif not np.array_equal(gt,base):raise RuntimeError('GT differs across seeds: '+fid)
    folder=out/'rerun'
    proto={'version':VERSION,'r6_gt_sha':sha_file(Path(a.r6_results)/'R6_GT_vehicle_per_episode.csv'),
       'primary_sha':sha_file(a.primary_episodes),'config_sha':sha_file(a.config),
       'settings_sha':sha_file(a.r5_settings),
       'lattice_sha':sha_file(ROOT/'radial_tiv/r5_lattice.py'),
       'projection_sha':sha_file(ROOT/'radial_tiv/geometry.py'),
       'script_sha':sha_file(__file__),
       'seed_sources':{src.parent.name:{'proto':sha_file(src/'_protocol.json'),
          'selected_npz':{g['frame_id']:sha_file(src/(g['frame_id']+'.npz')) for g in failures}}
          for src in sources},
       'diagnostic_variants':[name for name,_ in variants]+['predicted_risk_on_GT'],
       'limit':a.limit,'warning':'Do not replace original R6 GT reference with these search sensitivity results'}
    with run_lock(folder):
        ensure_protocol(folder,proto)
        parts=folder/'parts';parts.mkdir(parents=True,exist_ok=True)
        tasks=[]
        for g in failures:
            ep=original[g['episode_id']]
            for name,alt in variants:tasks.append((g,ep,name,alt,None))
            for src in sources:tasks.append((g,ep,'predicted_risk_on_GT',conf,src))
        result=[]
        for j,(g,ep,name,alt,risk_source) in enumerate(tasks):
            suffix=risk_source.parent.name if risk_source is not None else 'GT_only'
            path=parts/(ep['episode_id']+'__'+name+'__'+suffix+'.csv')
            if path.is_file():
                cached=read_csv(path)
                if len(cached)!=1 or cached[0].get('episode_id')!=ep['episode_id'] or cached[0].get('variant')!=name:
                    raise RuntimeError('Invalid partial result: '+str(path))
                result.append(cached[0]);continue
            r=run_trial(ep,sources[0],geom,car,alt,name,risk_source)
            if name=='exact_replay':
                if r['reason']!=g['gt_search_reason'] or int(r['expansions'])!=int(g['gt_search_expansions']):
                    raise RuntimeError('Original GT baseline does NOT reproduce '+ep['episode_id']+
                       '; stop, check code/config before interpreting sensitivity')
            atomic_csv(path,[r]);result.append(r)
            if (j+1)%15==0:print('GT diagnostic',j+1,'/',len(tasks),flush=True)
        atomic_csv(folder/'R6_GT_failure_lattice_sensitivity.csv',result)
        buckets=defaultdict(list)
        for r in result:buckets[(r['variant'],r['seed'])].append(r)
        summaries=[]
        for (name,seed),vv in sorted(buckets.items()):
            summaries.append({'variant':name,'seed':seed,'n_failed_gt_episodes':len(vv),
                 'returned_n':sum(int(r['returned']) for r in vv),
                 'safe_n':sum(int(r['vehicle_safe_success']) for r in vv),
                 'search_exhausted_n':sum(r['reason']=='search_exhausted' for r in vv),
                 'expansion_cap_n':sum(r['reason']=='expansion_cap' for r in vv),
                 'note':'Sensitivity on previously failed GT-lattice episodes; exploratory, not a new performance baseline'})
        atomic_csv(folder/'R6_GT_failure_sensitivity_summary.csv',summaries)
        atomic_json(folder/'checkpoint_failure_diagnostic.json',{'complete':True,
             'n_gt_failed_rechecked':len(failures),'n_tasks':len(tasks),
             'n_completed':len(result),'smoke_only':a.limit is not None})
    print('DIAGNOSTIC DONE',len(result),'trials ->',folder,flush=True)


def main(argv=None):
    a=parse_args(argv)
    if a.limit is not None and a.limit<1:raise ValueError('--limit must be positive')
    _,failed,paired=prior_rows(a.r6_results)
    out=Path(a.out_root)
    if a.phase in ('triage','all'):run_triage(out,a,failed,paired)
    if a.phase in ('rerun','all'):run_rerun(out,a,failed)

if __name__=='__main__':main()
