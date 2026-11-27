#!/usr/bin/env python3
"""R6.2: frozen 300-episode 2x2x2 search attribution (GT/predicted map,
zero/predicted-occupancy cost, heading resolution 32/64).

The same original R5 motion primitives, vehicle geometry, start/goal, search
budget, and sampled collision model are used in all arms. The exploration is
post-hoc (motivated by the 18 R6 failures) and NOT an independent test or proof
of physical reachability. GT + uniform is shared across training seeds.
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from dataclasses import replace
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload, run_lock
from radial_tiv.io import atomic_csv, atomic_json, read_csv, ensure_protocol, sha_file
from radial_tiv.benchmark import read_episodes,load_maps
from radial_tiv.geometry import project_occupancy
from radial_tiv.revision import geometry_from
from radial_tiv.r5_lattice import lattice_search, LatticeSettings, audit_poses, track_poses

VERSION='r6_2_full_factorial_1'
ROOT=Path(__file__).resolve().parents[1]
HEADINGS=(32,64)
MAPS=('gt','pred')
COSTS=('uniform','pred_occ')
LABELS=('map','cost','heading')
MAIN_METRICS=('returned','vehicle_safe_success','sampled_footprint_hit','tracker_collision')
COMPARE_METRICS=('returned','vehicle_safe_success')


def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--r5-settings',default='configs/r5_vehicle.json')
    p.add_argument('--primary-episodes',required=True)
    p.add_argument('--multi-seed-root',required=True,help='Contains seed_0000/predictions, seed_0001/predictions, seed_0002/predictions')
    p.add_argument('--out-root',required=True,help='NEW output folder; R6/R5 remains untouched')
    p.add_argument('--r6-results',help='Original R6_GT_lattice_v1 for STRICT 32-bin GT-uniform replay check')
    p.add_argument('--r5-results',help='Original R5_vehicle_boundary_v1 for STRICT 32-bin predicted-map replay checks')
    p.add_argument('--phase',choices=('prepare','evaluate','report','all'),default='all')
    p.add_argument('--limit',type=int,default=None,help='SMOKE ONLY, 1..299 episodes; requires separate output root')
    p.add_argument('--bootstrap-draws',type=int,default=2000)
    p.add_argument('--bootstrap-seed',type=int,default=62027)
    return p.parse_args(argv)


def check_configuration(settings):
    lattice=settings['lattice']; car=settings['car']
    conf=LatticeSettings(**lattice)
    if conf.heading_bins != 32:
        raise RuntimeError('R6.2 requires original R5 heading_bins=32, with declared alternative 64')
    if not math.isclose(conf.primitive_length_m,0.6):
        raise RuntimeError('Motion primitive MUST remain 0.6 m')
    if not math.isclose(conf.xy_bin_m,0.4):
        raise RuntimeError('XY quantization MUST remain 0.4 m')
    if not math.isclose(conf.collision_step_m,0.1):
        raise RuntimeError('Collision sampling MUST remain 0.1 m')
    if conf.max_expansions != 6000:
        raise RuntimeError('Maintain original 6000 expansion cap')
    if not math.isclose(settings['occupancy_threshold'],.5):
        raise RuntimeError('Original fixed occupancy threshold must equal 0.5')
    if not math.isclose(settings['lambda_risk'],1.):
        raise RuntimeError('Original lambda_risk must equal 1')
    if float(car['length_m'])!=4.5 or float(car['width_m'])!=1.8:
        raise RuntimeError('Maintain original 4.5x1.8 m vehicle footprint')
    return conf,car


def validate_inputs(a):
    original=read_episodes(a.primary_episodes)
    if len(original)!=300:raise RuntimeError('Frozen primary manifest must contain exactly 300 episodes')
    if len(set(e['frame_id'] for e in original))!=300:raise RuntimeError('Frozen primary manifest repeats a frame')
    if not all(e.get('sequence_id') for e in original):raise RuntimeError('Missing sequence ID')
    paths=sorted(Path(a.multi_seed_root).glob('seed_*/predictions'))
    if len(paths)!=3 or [p.parent.name for p in paths]!=['seed_0000','seed_0001','seed_0002']:
        raise RuntimeError('Expected seed_0000, seed_0001, seed_0002 prediction cache paths')
    for path in paths:
        if not (path/'_protocol.json').is_file():raise FileNotFoundError(path/'_protocol.json')
    if a.limit is not None and not (1<=a.limit<300):
        raise ValueError('--limit only accepts 1..299 (nonpublishable smoke mode)')
    if a.bootstrap_draws<100:raise ValueError('bootstrap-draws should be >=100')
    if a.limit:original=original[:a.limit]
    settings=json.loads(Path(a.r5_settings).read_text(encoding='utf8'))
    conf,car=check_configuration(settings)
    geom=geometry_from(cfgload(a.config))
    # Full hashes, not just size/mtime. Prevent silently mixing altered caches.
    fp=[]
    for e in original:
        item={'episode_id':e['episode_id'],'frame_id':e['frame_id'],'sequence_id':e['sequence_id']}
        gt_first=None
        for pd in paths:
            f=pd/(e['frame_id']+'.npz')
            if not f.is_file():raise FileNotFoundError(f)
            p,g,_=load_maps(f)
            h=hashlib.sha256(g.tobytes()).hexdigest()
            if gt_first is None:gt_first=h
            if gt_first!=h:raise RuntimeError('GT labels differ across training seeds for '+e['frame_id'])
            with np.load(f,allow_pickle=False) as z:
                if 'sequence_id' not in z.files or str(z['sequence_id'].item())!=e['sequence_id']:
                    raise RuntimeError('Sequence ID in prediction cache disagrees with episode: '+e['frame_id'])
            item[pd.parent.name+'_file_sha256']=sha_file(f)
        item['gt_mask_sha256']=gt_first
        fp.append(item)
    if a.r6_results:
        old=Path(a.r6_results)/'R6_GT_vehicle_per_episode.csv'
        if not old.is_file():raise FileNotFoundError(old)
        existing=read_csv(old)
        byep={r['episode_id']:r for r in existing}
        for e in original:
            if e['episode_id'] not in byep or byep[e['episode_id']]['frame_id']!=e['frame_id']:
                raise RuntimeError('Original R6 reference does not match frozen manifest')
        meta=Path(a.r6_results)/'_protocol.json'
        if meta.exists():
            oldp=json.loads(meta.read_text(encoding='utf8'))
            if oldp.get('primary_sha256') and oldp['primary_sha256']!=sha_file(a.primary_episodes):
                raise RuntimeError('Original R6 manifest SHA does not match')
    else:byep=None
    if a.r5_results:
        rp=Path(a.r5_results)/'R5_per_episode_all.csv'
        if not rp.is_file():raise FileNotFoundError(rp)
        prior=[r for r in read_csv(rp) if r['scenario']=='primary' and
               r['method'] in ('bilinear_astar_vehicle','bilinear_occ_vehicle')]
        old_r5={(r['seed'],r['episode_id'],r['method']):r for r in prior}
        if len(old_r5)!=len(prior):raise RuntimeError('Duplicate R5 rows')
        for pth in paths:
            for e in original:
                for method in ('bilinear_astar_vehicle','bilinear_occ_vehicle'):
                    k=(pth.parent.name,e['episode_id'],method)
                    if k not in old_r5 or old_r5[k]['frame_id']!=e['frame_id']:
                        raise RuntimeError('R5 primary reference missing or mismatched: '+str(k))
        r5proto=Path(a.r5_results)/'_protocol.json'
        if r5proto.is_file():
            pm=json.loads(r5proto.read_text(encoding='utf8'))
            if pm.get('r3_episode_sha') and pm['r3_episode_sha']!=sha_file(a.primary_episodes):
                raise RuntimeError('R5 reference episode SHA mismatch')
    else:old_r5=None
    proto={'version':VERSION,'code_sha256':{str(f.relative_to(ROOT)):sha_file(f) for f in [
          Path(__file__),ROOT/'radial_tiv/r5_lattice.py',ROOT/'radial_tiv/r4_vehicle.py',
          ROOT/'radial_tiv/geometry.py',ROOT/'radial_tiv/benchmark.py',ROOT/'radial_tiv/io.py']},
      'manifest_sha256':sha_file(a.primary_episodes),'config_sha256':sha_file(a.config),
      'settings_sha256':sha_file(a.r5_settings),'source_protocol_sha256':{
          p.parent.name:sha_file(p/'_protocol.json') for p in paths},
      'prediction_file_sha256':{row['frame_id']:{s:row[s+'_file_sha256'] for s in ('seed_0000','seed_0001','seed_0002')} for row in fp},
      'r6_reference_sha256':sha_file(Path(a.r6_results)/'R6_GT_vehicle_per_episode.csv') if a.r6_results else None,
      'r5_reference_sha256':sha_file(Path(a.r5_results)/'R5_per_episode_all.csv') if a.r5_results else None,
      'n_episodes':len(original),'smoke_only':bool(a.limit),'heading_bins':HEADINGS,
      'blocked_maps':MAPS,'cost_policies':COSTS,'bootstrap_draws':a.bootstrap_draws,
      'bootstrap_seed':a.bootstrap_seed,'paths':{
          'predictions':[str(p.resolve()) for p in paths],
          'manifest':str(Path(a.primary_episodes).resolve())},
      'interpretation':'POST-HOC sensitivity; finite motion lattice, not physical reachability proof'}
    return original,paths,fp,proto,geom,conf,car,settings,byep,old_r5


def one_trial(e,pred,gt,geom,conf,car,heading,map_type,cost):
    conf=replace(conf,heading_bins=heading)
    map_occ=gt if map_type=='gt' else pred
    blocked=np.asarray(map_occ>=.5,dtype=bool)
    risk=np.zeros_like(pred,dtype=np.float32) if cost=='uniform' else np.asarray(pred,dtype=np.float32)
    start=(float(e['start_x_m']),float(e['start_y_m']),float(e.get('start_yaw_rad') or 0.))
    goal=(float(e['goal_x_m']),float(e['goal_y_m']))
    path,stats=lattice_search(blocked,risk,geom,start,goal,car,conf,lambda_risk=1.,car_margin_m=0.)
    gt_blocked=np.asarray(gt>=.5,dtype=bool)
    audit=audit_poses(path,gt_blocked,geom,car)
    tracking,_=track_poses(path,gt_blocked,geom,car,float(car['tracking_speed_mps']),trace=False)
    returned=int(path is not None)
    safe=int(returned and not audit['footprint_label_hit'] and not tracking['tracker_collision']
        and tracking['tracker_reached'] and tracking['tracker_within_error'])
    if not returned:reason=stats['reason']
    elif audit['footprint_label_hit']:reason='GT_sampled_footprint_hit'
    elif tracking['tracker_collision']:reason='GT_tracker_footprint_hit'
    elif not tracking['tracker_reached']:reason='tracker_not_reached'
    elif not tracking['tracker_within_error']:reason='tracking_error_limit'
    else:reason='vehicle_safe_success'
    return {'episode_id':e['episode_id'],'frame_id':e['frame_id'],
      'sequence_id':e['sequence_id'],'heading_bins':heading,'map_source':map_type,
      'cost_source':cost,'blocked_threshold':.5,'primitive_length_m':conf.primitive_length_m,
      'xy_bin_m':conf.xy_bin_m,'max_expansions':conf.max_expansions,
      'returned':returned,'search_reason':stats['reason'],'outcome':reason,
      'vehicle_safe_success':safe,'sampled_footprint_hit':audit['footprint_label_hit'],
      'tracker_collision':tracking['tracker_collision'],'tracker_reached':tracking['tracker_reached'],
      'tracker_within_error':tracking['tracker_within_error'],
      'tracker_max_error_m':tracking.get('tracker_max_error_m'),
      'tracker_steer_saturation_steps':tracking.get('tracker_steer_saturation_steps'),
      'path_length_m':stats['distance_m'],'search_expansions':int(stats['expansions']),
      'search_generated':int(stats['generated']),'search_ms':float(stats['search_ms']),
      'interpretation':'finite lattice; sampled static footprint + offline tracker'}


def partpath(out,head,map_type,cost,eid,seed):
    return out/'parts'/('h'+str(head))/map_type/cost/seed/(eid+'.csv')


def read_part(path,heading,map_type,cost,e):
    rows=read_csv(path)
    if len(rows)!=1:raise RuntimeError('Corrupted or duplicate partial: '+str(path))
    r=rows[0]
    if (r['episode_id']!=e['episode_id'] or r['frame_id']!=e['frame_id'] or
        int(r['heading_bins'])!=heading or r['map_source']!=map_type or r['cost_source']!=cost):
        raise RuntimeError('Stale or corrupted partial: '+str(path))
    return r


def run_evaluate(a,out,episodes,paths,geom,conf,car,old_reference,old_r5):
    total=2*len(episodes)*(1+3*3) # two headings * (one shared GT-uniform + 3 seed-specific * 3 arms)
    done=0
    # GT-uniform shared between seeds because label maps and endpoints are identical.
    for e in episodes:
        src=paths[0]/(e['frame_id']+'.npz')
        for heading in HEADINGS:
            f=partpath(out,heading,'gt','uniform',e['episode_id'],'SHARED_GT')
            if f.exists():read_part(f,heading,'gt','uniform',e)
            else:
                _,gt,_=load_maps(src)
                gt_cart,_=project_occupancy(gt,geom,'bilinear','occupied')
                p=np.zeros_like(gt_cart,dtype=np.float32)
                r=one_trial(e,p,gt_cart,geom,conf,car,heading,'gt','uniform')
                r['seed']='SHARED_GT';atomic_csv(f,[r])
                if heading==32 and old_reference is not None:
                    old=old_reference[e['episode_id']]
                    if (r['search_reason']!=old['gt_search_reason'] or
                          int(r['search_expansions'])!=int(old['gt_search_expansions']) or
                          int(r['search_generated'])!=int(old['gt_search_generated']) or
                          int(r['vehicle_safe_success'])!=int(old['gt_vehicle_safe_success'])):
                        f.unlink(missing_ok=True)
                        raise RuntimeError('R6 original GT reference mismatch: '+e['episode_id'])
            done+=1
        if done%100==0:print('R6.2 shared GT-uniform',done,'/',total,flush=True)
    for pd in paths:
        seed=pd.parent.name
        for i,e in enumerate(episodes):
            tasks=[(h,m,c) for h in HEADINGS for m,c in (
              ('gt','pred_occ'),('pred','uniform'),('pred','pred_occ'))]
            absent=[(h,m,c) for h,m,c in tasks if not partpath(out,h,m,c,e['episode_id'],seed).is_file()]
            if absent:
                pred,gt,_=load_maps(pd/(e['frame_id']+'.npz'))
                gt_cart,_=project_occupancy(gt,geom,'bilinear','occupied')
                pred_cart,_=project_occupancy(pred,geom,'bilinear','occupied')
            for h,m,c in tasks:
                f=partpath(out,h,m,c,e['episode_id'],seed)
                if f.exists():read_part(f,h,m,c,e)
                else:
                    r=one_trial(e,pred_cart,gt_cart,geom,conf,car,h,m,c)
                    r['seed']=seed
                    if old_r5 is not None and h==32 and m=='pred':
                        key=(seed,e['episode_id'],'bilinear_astar_vehicle' if c=='uniform' else 'bilinear_occ_vehicle')
                        ref=old_r5[key]
                        if (int(r['returned'])!=1-int(ref['planner_failed']) or
                            int(r['vehicle_safe_success'])!=int(ref['vehicle_safe_success']) or
                            r['outcome']!=ref['failed_reason'] or
                            int(r['search_expansions'])!=int(ref['search_expansions']) or
                            int(r['search_generated'])!=int(ref['search_generated'])):
                            raise RuntimeError('32-bin predicted lattice does not reproduce R5: '+str(key))
                    atomic_csv(f,[r])
                done+=1
            if (i+1)%50==0:
                print('R6.2',seed,i+1,'/',len(episodes),'episodes complete',flush=True)
    if done!=total:raise RuntimeError('Unexpected task count')
    atomic_json(out/'checkpoint_02.json',{'complete':True,'unique_trials':total,
      'episode_count':len(episodes),'seed_count':len(paths),'all_partial_csv':True,
      'original_R6_32_heading_replay':('verified' if old_reference else 'not_supplied'),
      'original_R5_32_heading_predicted_replay':('verified' if old_r5 else 'not_supplied'),
      'note':'GT-uniform is shared; repeated per seed in reporting ONLY for paired comparisons'})


def collect(out,episodes,paths):
    rows=[]
    for pd in paths:
        seed=pd.parent.name
        for e in episodes:
            for h in HEADINGS:
                for m in MAPS:
                    for c in COSTS:
                        actual_seed='SHARED_GT' if (m,c)==('gt','uniform') else seed
                        f=partpath(out,h,m,c,e['episode_id'],actual_seed)
                        if not f.is_file():raise FileNotFoundError('R6.2 incomplete; missing '+str(f))
                        r=read_part(f,h,m,c,e)
                        r=dict(r,seed=seed,shared_gt_uniform=int((m,c)==('gt','uniform')))
                        rows.append(r)
    expected=len(episodes)*len(paths)*len(HEADINGS)*len(MAPS)*len(COSTS)
    if len(rows)!=expected:raise RuntimeError('Unexpected row count')
    keys={(r['seed'],r['episode_id'],r['heading_bins'],r['map_source'],r['cost_source']) for r in rows}
    if len(keys)!=expected:raise RuntimeError('Duplicate per-episode factorial output')
    return rows


def intv(x):return int(float(x)) if x not in (None,'') else 0

def mean_finite(values):
    values=[float(x) for x in values if x not in ('',None,'None','nan') and math.isfinite(float(x))]
    return float(np.mean(values)) if values else None


def summarize(rows,fields):
    buckets=defaultdict(list)
    for r in rows:buckets[tuple(r[k] for k in fields)].append(r)
    result=[]
    for k,rr in sorted(buckets.items()):
        n=len(rr);b={'n_episodes':n,**dict(zip(fields,k))}
        for measure in MAIN_METRICS:
            count=sum(intv(r[measure]) for r in rr)
            b[measure+'_n']=count;b[measure+'_pct']=100*count/n
        for status in ('search_exhausted','expansion_cap','predicted_invalid_start','goal_outside_grid',
                       'GT_sampled_footprint_hit','GT_tracker_footprint_hit',
                       'tracker_not_reached','tracking_error_limit'):
            b[status+'_n']=sum(r['outcome']==status for r in rr)
        b['search_ms_mean']=mean_finite([r['search_ms'] for r in rr]);b['search_ms_p95']=float(np.percentile([float(r['search_ms']) for r in rr],95))
        b['expanded_mean']=mean_finite([r['search_expansions'] for r in rr])
        b['path_length_returned_mean_m']=mean_finite([r['path_length_m'] for r in rr if intv(r['returned'])])
        result.append(b)
    return result


def pairing(rows):
    by=defaultdict(dict)
    for r in rows:
        k=(r['seed'],r['episode_id']);p=(int(r['heading_bins']),r['map_source'],r['cost_source'])
        if p in by[k]:raise RuntimeError('Duplicated factorial cell')
        by[k][p]=r
    paired=[]
    for (seed,eid),v in sorted(by.items()):
        if len(v)!=8:raise RuntimeError('Unbalanced 2x2x2 for '+eid)
        for heading in HEADINGS:
            for cost in COSTS:
                paired.append(pair_one(v[(heading,'gt',cost)],v[(heading,'pred',cost)],'map',seed,eid,
                                       heading, cost, 'gt','pred'))
            for m in MAPS:
                paired.append(pair_one(v[(heading,m,'uniform')],v[(heading,m,'pred_occ')],'cost',seed,eid,
                                       heading,m,'uniform','pred_occ'))
        for m in MAPS:
            for c in COSTS:
                paired.append(pair_one(v[(32,m,c)],v[(64,m,c)],'heading',seed,eid,
                                       m,c,'32','64'))
    return paired


def pair_one(a,b,factor,seed,eid,control,control2,level_a,level_b):
    result={'seed':seed,'episode_id':eid,'sequence_id':a['sequence_id'],
       'comparison_factor':factor,'held_fixed_1':control,'held_fixed_2':control2,
       'A_level':level_a,'B_level':level_b,
       'A_heading_bins':a['heading_bins'],'A_map_source':a['map_source'],'A_cost_source':a['cost_source'],
       'B_heading_bins':b['heading_bins'],'B_map_source':b['map_source'],'B_cost_source':b['cost_source'],
       'A_search_reason':a['search_reason'],'B_search_reason':b['search_reason'],
       'A_outcome':a['outcome'],'B_outcome':b['outcome']}
    for met in COMPARE_METRICS:
        va=intv(a[met]);vb=intv(b[met]);result['A_'+met]=va;result['B_'+met]=vb
        result['delta_B_minus_A_'+met]=vb-va
        result['discordant_'+met]=int(va!=vb)
    result['delta_B_minus_A_search_ms']=float(b['search_ms'])-float(a['search_ms'])
    result['delta_B_minus_A_expansions']=intv(b['search_expansions'])-intv(a['search_expansions'])
    return result


def ci_cluster(rows,metric,draws,seed):
    # Nonparametric cluster bootstrap by sequence, preserving all seed results for each sequence.
    clusters=defaultdict(list)
    for r in rows:clusters[r['sequence_id']].append(float(r['delta_B_minus_A_'+metric]))
    ids=sorted(clusters);rng=np.random.default_rng(seed)
    if len(ids)<2:return None,None
    vals=[]
    for _ in range(draws):
        samples=rng.choice(len(ids),size=len(ids),replace=True)
        arr=[d for j in samples for d in clusters[ids[int(j)]]]
        vals.append(float(100*np.mean(arr)))
    return map(float,np.percentile(vals,[2.5,97.5]))


def paired_summary(paired,draws,bootstrap_seed):
    groups=defaultdict(list)
    for row in paired:
        key=(row['comparison_factor'],str(row['held_fixed_1']),str(row['held_fixed_2']),
             row['A_level'],row['B_level'])
        groups[key].append(row)
    summary=[];by_seed=[]
    for key,grp in sorted(groups.items()):
        factor,fixed1,fixed2,la,lb=key
        seeds=sorted(set(r['seed'] for r in grp))
        for sd in seeds:
            vals=[r for r in grp if r['seed']==sd]
            item={'seed':sd,'factor':factor,'held_fixed_1':fixed1,'held_fixed_2':fixed2,
                  'A_level':la,'B_level':lb,'n_episodes':len(vals),'n_sequences':len({r['sequence_id'] for r in vals})}
            for met in COMPARE_METRICS:
                arr=np.array([int(r['delta_B_minus_A_'+met]) for r in vals])
                item['delta_B_minus_A_'+met+'_pp']=float(100*np.mean(arr))
                item['B_better_'+met+'_n']=int(np.sum(arr>0))
                item['B_worse_'+met+'_n']=int(np.sum(arr<0))
            by_seed.append(item)
        rr={'factor':factor,'held_fixed_1':fixed1,'held_fixed_2':fixed2,'A_level':la,'B_level':lb,
            'n_rows_with_repeated_seeds':len(grp),'n_unique_episodes':len({r['episode_id'] for r in grp}),
            'n_sequences':len({r['sequence_id'] for r in grp}),'n_seeds':len(seeds),
            'note':'Paired cluster bootstrap by sequence; preserve seed repeats; only four test sequences'}
        for met in COMPARE_METRICS:
            arr=np.array([int(r['delta_B_minus_A_'+met]) for r in grp])
            rr['delta_B_minus_A_'+met+'_pp']=float(100*np.mean(arr))
            rr['B_better_'+met+'_n']=int(np.sum(arr>0))
            rr['B_worse_'+met+'_n']=int(np.sum(arr<0))
            lo,hi=ci_cluster(grp,met,draws,bootstrap_seed+sum(map(ord,''.join(key)))+(0 if met=='returned' else 1))
            rr['ci95_low_'+met+'_pp']=lo;rr['ci95_high_'+met+'_pp']=hi
        summary.append(rr)
    return by_seed,summary


def failure_decomposition(paired):
    """Mutually exclusive path-return and vehicle-safe outcomes per paired arm."""
    groups=defaultdict(list)
    for r in paired:
        key=(r['seed'],r['comparison_factor'],str(r['held_fixed_1']),str(r['held_fixed_2']),
             r['A_level'],r['B_level'])
        groups[key].append(r)
    report=[]
    for key,grp in sorted(groups.items()):
        sd,factor,f1,f2,la,lb=key
        item=dict(seed=sd,factor=factor,held_fixed_1=f1,held_fixed_2=f2,
                  A_level=la,B_level=lb,n_episodes=len(grp))
        for name,metric in (('path','returned'),('vehicle','vehicle_safe_success')):
            aa=[int(r['A_'+metric]) for r in grp]
            bb=[int(r['B_'+metric]) for r in grp]
            item[name+'_both_success_n']=sum(x==1 and y==1 for x,y in zip(aa,bb))
            item[name+'_A_only_success_n']=sum(x==1 and y==0 for x,y in zip(aa,bb))
            item[name+'_B_only_success_n']=sum(x==0 and y==1 for x,y in zip(aa,bb))
            item[name+'_neither_success_n']=sum(x==0 and y==0 for x,y in zip(aa,bb))
            if sum(item[name+'_'+label+'_n'] for label in (
                'both_success','A_only_success','B_only_success','neither_success'))!=len(grp):
                raise RuntimeError('Outcome decomposition not exhaustive')
        report.append(item)
    return report


def run_report(a,out,eps,paths):
    rows=collect(out,eps,paths)
    paired=pairing(rows)
    summary=summarize(rows,('heading_bins','map_source','cost_source','seed'))
    sequence=summarize(rows,('heading_bins','map_source','cost_source','seed','sequence_id'))
    by_seed,CI=paired_summary(paired,a.bootstrap_draws,a.bootstrap_seed)
    decomposition=failure_decomposition(paired)
    atomic_csv(out/'R6_2_per_episode.csv',rows)
    atomic_csv(out/'R6_2_summary_by_seed.csv',summary)
    atomic_csv(out/'R6_2_summary_by_sequence.csv',sequence)
    atomic_csv(out/'R6_2_paired_per_episode.csv',paired)
    atomic_csv(out/'R6_2_paired_by_seed.csv',by_seed)
    atomic_csv(out/'R6_2_paired_cluster_CI.csv',CI)
    atomic_csv(out/'R6_2_failure_decomposition.csv',decomposition)
    failures=[]
    for row in rows:
        if not intv(row['returned']):
            failures.append({k:row[k] for k in ('seed','episode_id','sequence_id','heading_bins',
                             'map_source','cost_source','search_reason','search_expansions','search_generated')})
    atomic_csv(out/'R6_2_failure_cases.csv',failures,
      fields=['seed','episode_id','sequence_id','heading_bins','map_source','cost_source','search_reason','search_expansions','search_generated'])
    checks=[{'check':'n_episode_manifest','actual':len(eps),'expected':300 if a.limit is None else a.limit,
              'pass':int(len(eps)==(300 if a.limit is None else a.limit))},
            {'check':'n_factorial_rows','actual':len(rows),'expected':len(eps)*3*8,
              'pass':int(len(rows)==len(eps)*3*8)},
            {'check':'n_unique_keys','actual':len({(r['seed'],r['episode_id'],r['heading_bins'],r['map_source'],r['cost_source']) for r in rows}),
             'expected':len(rows),'pass':int(len({(r['seed'],r['episode_id'],r['heading_bins'],r['map_source'],r['cost_source']) for r in rows})==len(rows))},
            {'check':'paired_records','actual':len(paired),'expected':len(eps)*3*12,
             'pass':int(len(paired)==len(eps)*3*12)},
            {'check':'all_three_seeds','actual':len({r['seed'] for r in rows}),'expected':3,
             'pass':int(len({r['seed'] for r in rows})==3)},
            {'check':'GT_uniform_equal_across_seeds','actual':int(all(len({(r['returned'],r['vehicle_safe_success'],r['search_expansions'],r['search_reason']) for r in rows if r['episode_id']==e['episode_id'] and int(r['heading_bins'])==h and r['map_source']=='gt' and r['cost_source']=='uniform'})==1 for e in eps for h in HEADINGS)),
             'expected':1,'pass':int(all(len({(r['returned'],r['vehicle_safe_success'],r['search_expansions'],r['search_reason']) for r in rows if r['episode_id']==e['episode_id'] and int(r['heading_bins'])==h and r['map_source']=='gt' and r['cost_source']=='uniform'})==1 for e in eps for h in HEADINGS))}]
    atomic_csv(out/'R6_2_validation.csv',checks)
    if not all(x['pass'] for x in checks):raise RuntimeError('R6.2 report validation FAIL')
    atomic_json(out/'checkpoint_03.json',{'complete':True,'factorial_rows':len(rows),
      'paired_rows':len(paired),'decomposition_rows':len(decomposition),'n_seed':3,'n_episodes':len(eps),'smoke_only':a.limit is not None,
      'meaning':'POST-HOC finite-lattice sensitivity; not proof that prediction alone caused all search failures'})
    print('R6.2 REPORT DONE: rows',len(rows),'paired',len(paired),flush=True)


def main(argv=None):
    a=cli(argv)
    episodes,paths,manifest,proto,geom,conf,car,settings,old,old_r5=validate_inputs(a)
    out=Path(a.out_root)
    with run_lock(out):
        ensure_protocol(out,proto)
        atomic_csv(out/'R6_2_frozen_input_manifest.csv',manifest)
        atomic_json(out/'checkpoint_01.json',{'complete':True,'n_episodes':len(episodes),
           'n_seeds':len(paths),'gt_masks_match_all_seeds':True,'frozen_2x2x2':True,
           'source_sha256_verified':True,'smoke_only':a.limit is not None})
        if a.phase=='prepare':
            print('R6.2 PREPARE PASS:',len(episodes),'episodes; 3 seeds; no experiments run');return
        if a.phase in ('evaluate','all'):run_evaluate(a,out,episodes,paths,geom,conf,car,old,old_r5)
        if a.phase in ('report','all'):run_report(a,out,episodes,paths)

if __name__=='__main__':main()
