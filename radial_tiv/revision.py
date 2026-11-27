"""Reproducible, resuming per-episode benchmark and per-frame map diagnostics."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.stats import beta, binomtest
from .benchmark import read_episodes,load_maps,make_conditions,evaluate_episodes,summarize,paired_main_comparisons
from .geometry import Geometry
from .map_metrics import polar_counts,cartesian_counts,aggregate_counts
from .io import atomic_csv, atomic_json, read_csv, sha_file, ensure_protocol


def geometry_from(cfg):return Geometry(**cfg['geometry'])


def conditions_from(cfg,suites=None):
    c=make_conditions(thresholds=cfg['ablations']['thresholds'],
                      lambdas=cfg['ablations']['lambdas'],speeds=cfg['ablations']['assumed_speed_sweep_mps'],
                      inflation_radius_m=cfg['ablations'].get('inflation_radius_m',1.0))
    if suites:c=[x for x in c if x['suite'] in suites]
    if not c:raise ValueError('Empty conditions selection')
    return c


def revision_benchmark(cfg,predictions,episodes_csv,out,endpoint_mode='gt',assumed_speed=None,suites=None,limit=None):
    out=Path(out);eps=read_episodes(episodes_csv)
    if limit is not None:eps=eps[:limit]
    cond=conditions_from(cfg,suites)
    pred_prov=Path(predictions)/'_protocol.json'
    if not pred_prov.exists():raise ValueError('Prediction directory lacks provenance; use predict command')
    proto={'geometry':cfg['geometry'],'planner':cfg['planner'],'conditions':cond,
           'revision_code_sha256':sha_file(Path(__file__)),
           'benchmark_code_sha256':sha_file(Path(__file__).parent/'benchmark.py'),
           'geometry_code_sha256':sha_file(Path(__file__).parent/'geometry.py'),
           'planning_code_sha256':sha_file(Path(__file__).parent/'planning.py'),
           'episode_sha256':sha_file(episodes_csv),'prediction_protocol_sha256':sha_file(pred_prov),
           'episode_ids':[x['episode_id'] for x in eps],
           'endpoint_mode':endpoint_mode,'assumed_speed_mps':assumed_speed,
           'interpretation':'New episodes or retrained checkpoints must not be described as original paper Table II.'}
    ensure_protocol(out,proto)
    parts=out/'episode_parts';parts.mkdir(exist_ok=True)
    for i,e in enumerate(eps):
        part=parts/f"{e['episode_id']}.csv"
        if part.exists():
            data=read_csv(part)
            if (len(data)==len(cond) and
                sorted((d['suite'],d['projection'],d['policy'],float(d['threshold']),float(d['lambda_risk']),d['outside']) for d in data)==
                sorted((c['suite'],c['projection'],c['policy'],float(c['threshold']),float(c['lambda_risk']),c['outside']) for c in cond)):
                continue
            raise RuntimeError(f'Incomplete or corrupted episode result {part}; inspect/remove that file')
        rows=evaluate_episodes([e],predictions,geometry_from(cfg),cond,endpoint_mode=endpoint_mode,
                               strict_shape=True,fixed_speed_mps=assumed_speed)
        atomic_csv(part,rows)
        if i%10==0:print(f'BENCH episode {i+1}/{len(eps)} completed',flush=True)
    rows=[]
    for e in eps:rows.extend(read_csv(parts/f"{e['episode_id']}.csv"))
    # restore numeric fields for correct statistical analysis (CSV values are strings).
    integers=['failed','collision','safe_success','original_endpoint_outside_grid','astar_expanded','astar_popped','path_90deg_turns','route_false_free_cells','route_nodes']
    floats=['threshold','lambda_risk','speed_mps','start_reloc_m','goal_reloc_m',
            'path_length_m','projection_ms','risk_plus_connectivity_ms','astar_ms',
            'start_x_m','start_y_m','goal_x_m','goal_y_m','requested_distance_m',
            'inflation_radius_m','min_gt_center_clearance_m']
    for r in rows:
        for key in integers:
            if key not in r:raise RuntimeError(f'Old/incompatible CSV schema ({key} absent). Use NEW run directory.')
            r[key]=int(r[key])
        for key in floats:
            if r.get(key,'') not in ('',None):r[key]=float(r[key])
            else:r[key]=None
        if r.get('speed_setting_mps','') not in ('',None):r['speed_setting_mps']=float(r['speed_setting_mps'])
        else:r['speed_setting_mps']=None
    atomic_csv(out/'per_episode.csv',rows)
    summary=summarize(rows)
    def ci_exact(k,n):
        if n==0:return (None,None)
        return (0.0 if k==0 else 100.*float(beta.ppf(.025,k,n-k+1)),
                100.0 if k==n else 100.*float(beta.ppf(.975,k+1,n-k)))
    for item in summary:
        n=int(item['n']);fail=int(item['fail_n']);coll=int(item['collision_n'])
        item['fail_ci95_low_pct'],item['fail_ci95_high_pct']=ci_exact(fail,n)
        item['collision_all_ci95_low_pct'],item['collision_all_ci95_high_pct']=ci_exact(coll,n)
        item['collision_cond_ci95_low_pct'],item['collision_cond_ci95_high_pct']=ci_exact(coll,n-fail)
        item['safe_success_ci95_low_pct'],item['safe_success_ci95_high_pct']=ci_exact(int(item['safe_success_n']),n)
    atomic_csv(out/'summary.csv',summary)
    # Manuscript-ready, filtered CSV tables; the original paper values are NEVER inserted.
    main_table=[{'policy':r['policy'],'n':r['n'],'collision_all_pct':r['collision_pct_all'],
        'failure_pct':r['fail_pct'],'collision_conditional_pct':r['collision_pct_conditional'],
        'safe_success_pct':r['safe_success_pct'],'mean_path_length_m':r['avg_path_m']}
        for r in summary if r['suite']=='main']
    atomic_csv(out/'table_II_new.csv',main_table)
    atomic_csv(out/'fig2_threshold_data.csv',[r for r in summary if r['suite']=='threshold'])
    atomic_csv(out/'fig2_lambda_data.csv',[r for r in summary if r['suite']=='lambda'])
    atomic_csv(out/'projection_ablation.csv',[r for r in summary if r['suite']=='projection'])
    atomic_csv(out/'inflation_clearance_ablation.csv',[r for r in summary if r['suite']=='inflation'])
    atomic_csv(out/'speed_sensitivity.csv',[r for r in summary if r['suite']=='speed_cost_only'])
    atomic_csv(out/'paired_main.csv',paired_main_comparisons(rows,seed=int(cfg['seed'])))
    main=[r for r in rows if r['suite']=='main']
    lookup={(r['policy'],r['episode_id']):r for r in main}
    comparisons=[]
    ids=[r['episode_id'] for r in main if r['policy']=='pred_astar']
    for left,right in [('pred_astar','pointwise'),('pred_astar','density'),
                       ('pred_astar','speed'),('density','speed')]:
        shared=[(lookup[(left,e)],lookup[(right,e)]) for e in ids
                if (left,e) in lookup and (right,e) in lookup
                and lookup[(left,e)]['failed']==0 and lookup[(right,e)]['failed']==0]
        a=np.array([int(x['collision']) for x,y in shared]);b=np.array([int(y['collision']) for x,y in shared])
        recovered=int(((a==1)&(b==0)).sum());worsened=int(((a==0)&(b==1)).sum())
        discordant=recovered+worsened
        comparisons.append({'policy_before':left,'policy_after':right,'common_successful_episodes':len(shared),
            'collision_before_n':int(a.sum()),'collision_after_n':int(b.sum()),
            'collision_reduced_n':recovered,'collision_increased_n':worsened,
            'paired_collision_change_pp':100*(float(b.mean()-a.mean()) if len(a) else 0.),
            'exact_mcnemar_p':float(binomtest(recovered,discordant,.5).pvalue) if discordant else 1.})
    atomic_csv(out/'paired_collision_conditional.csv',comparisons)
    # Path lengths are compared on the SAME pairwise successful episodes only.
    length_rows=[]
    for left,right in [('pred_astar','pointwise'),('pred_astar','density'),
                       ('pred_astar','speed'),('density','speed')]:
        both=[(lookup[(left,e)],lookup[(right,e)]) for e in ids
              if (left,e) in lookup and (right,e) in lookup
              and not lookup[(left,e)]['failed'] and not lookup[(right,e)]['failed']]
        diff=np.asarray([b['path_length_m']-a['path_length_m'] for a,b in both])
        length_rows.append({'baseline':left,'method':right,'n_matched':len(both),
            'mean_baseline_m':float(np.mean([a['path_length_m'] for a,b in both])) if both else None,
            'mean_method_m':float(np.mean([b['path_length_m'] for a,b in both])) if both else None,
            'mean_paired_change_m':float(np.mean(diff)) if len(diff) else None,
            'median_paired_change_m':float(np.median(diff)) if len(diff) else None,
            'p95_abs_paired_change_m':float(np.percentile(np.abs(diff),95)) if len(diff) else None})
    atomic_csv(out/'paired_path_lengths.csv',length_rows)
    # Paired projection/inflation safe-success differences; the feasible sets
    # can differ, so safe success (not conditional collision) is primary.
    proj=[r for r in rows if r['suite'] in ('projection','inflation')]
    paired_baselines=[]
    for suite in ('projection','inflation'):
        for pol in ('density','pred_astar') if suite=='projection' else ('hard_inflation','soft_inflation','clearance'):
            target=[r for r in proj if r['suite']==suite and r['policy']==pol]
            basepol='density' if suite=='inflation' else pol
            refrows=[r for r in rows if r['suite']=='main' and r['policy']==basepol]
            ref={r['episode_id']:r for r in refrows}
            for method in sorted(set(r['projection'] for r in target)):
                compare=[r for r in target if r['projection']==method]
                matched=[(ref[r['episode_id']],r) for r in compare if r['episode_id'] in ref]
                if not matched:continue
                delta=np.asarray([b['safe_success']-a['safe_success'] for a,b in matched],dtype=float)
                group=np.asarray([str(a.get('sequence_id','')) for a,b in matched])
                clustering=bool(np.all(group!=''))
                group=np.asarray(group if clustering else [str(i) for i in range(len(matched))])
                unique=np.unique(group);rng=np.random.default_rng(int(cfg['seed'])+739)
                vals=[]
                if len(unique)>=2:
                    subsets=[np.flatnonzero(group==u) for u in unique]
                    for _ in range(2000):
                        selected=rng.integers(len(unique),size=len(unique))
                        inds=np.concatenate([subsets[j] for j in selected])
                        vals.append(float(np.mean(delta[inds])))
                low,high=np.percentile(vals,[2.5,97.5]) if vals else (None,None)
                paired_baselines.append({'suite':suite,'baseline':basepol,'method':pol,
                    'projection':method,'n':len(matched),'n_clusters':len(unique),
                    'bootstrap_unit':'sequence' if clustering else 'episode',
                    'safe_success_delta_pp':100*float(np.mean(delta)),
                    'ci95_low_pp':100*low if low is not None else None,
                    'ci95_high_pp':100*high if high is not None else None})
    atomic_csv(out/'paired_projection_inflation.csv',paired_baselines)
    reasons=[]
    for r in rows:
        if r['suite']=='main':reasons.append({'episode_id':r['episode_id'],'frame_id':r['frame_id'],
            'policy':r['policy'],'endpoint_mode':r['endpoint_mode'],'failure_reason':r['reason'],
            'start_relocation_m':r['start_reloc_m'],'goal_relocation_m':r['goal_reloc_m'],
            'sequence_id':r['sequence_id'],'scene_type':r['scene_type'],
            'start_goal_distance_m':r['requested_distance_m']})
    atomic_csv(out/'failure_reasons.csv',reasons)
    runtime=[{'suite':r['suite'],'projection':r['projection'],'policy':r['policy'],
              'threshold':r['threshold'],'lambda_risk':r['lambda_risk'],
              'n':r['n'],'avg_projection_ms':r['avg_projection_ms'],
              'avg_risk_plus_connectivity_ms':r['avg_risk_plus_connectivity_ms'],
              'avg_astar_ms':r['avg_astar_ms'],
             'p95_astar_ms':r['p95_astar_ms'],'mean_astar_expanded':r['mean_astar_expanded'],
             'mean_astar_ms_returned':r['mean_astar_ms_returned'],
             'mean_astar_ms_failed':r['mean_astar_ms_failed']} for r in summary]
    atomic_csv(out/'planner_latency.csv',runtime)
    atomic_json(out/'report.json',{'episodes':len(eps),'rows':len(rows),'endpoint_mode':endpoint_mode,
        'note':'Projection timing is cached-per-map; benchmark timings exclude model inference and dataset loading. CPU/GPU and hardware must be reported.',
        'main':[r for r in summary if r['suite']=='main']})
    return summary


def eval_maps(cfg,predictions,episodes_csv,out,method_name='DeepWave_UNetSmall_retrained'):
    out=Path(out)
    if episodes_csv is None:
        frame_ids=sorted(p.stem for p in Path(predictions).glob('*.npz'))
        if not frame_ids:raise ValueError('No prediction maps for full-test evaluation')
    else:
        eps=read_episodes(episodes_csv)
        frame_ids=sorted(set(e['frame_id'] for e in eps))
    protocol_path=Path(predictions)/'_protocol.json'
    if not protocol_path.exists():raise ValueError('Prediction directory lacks provenance')
    ensure_protocol(out,{'geometry':cfg['geometry'],'thresholds':cfg['ablations']['thresholds'],
        'frames':frame_ids,'episodes_sha':sha_file(episodes_csv) if episodes_csv else None,
        'full_test':episodes_csv is None,'method_name':method_name,
        'pred_protocol_sha':sha_file(protocol_path),
        'map_eval_code_sha256':sha_file(Path(__file__)),
        'map_metrics_code_sha256':sha_file(Path(__file__).parent/'map_metrics.py'),
        'geometry_code_sha256':sha_file(Path(__file__).parent/'geometry.py')})
    parts=out/'frame_parts';parts.mkdir(exist_ok=True)
    for index,fid in enumerate(frame_ids):
        path=parts/f'{fid}.csv'
        if path.exists():
            check=read_csv(path)
            expected=len(cfg['ablations']['thresholds'])*6
            if len(check)!=expected or not {'tp','tn','fp','fn','frame_id'}.issubset(check[0]):
                raise RuntimeError(f'Incomplete/corrupt frame result {path}: remove it and rerun')
            continue
        pp,gt,_=load_maps(Path(predictions)/f'{fid}.npz')
        rows=[]
        for threshold in cfg['ablations']['thresholds']:
            for name,c in polar_counts(pp,gt,threshold,r_max=float(cfg['geometry']['r_max'])).items():
                rows.append(dict(frame_id=fid,grid=f'polar_{name}',projection='none',threshold=threshold,
                                 outside='occupied',**c))
            for method in ('nearest','bilinear','conservative5','max_overlap_bound'):
                c=cartesian_counts(pp,gt,geometry_from(cfg),method,threshold)
                rows.append(dict(frame_id=fid,grid='cartesian_seen_only',projection=method,threshold=threshold,
                                 outside='occupied',**c))
        atomic_csv(path,rows)
        if index%100==0:print(f'MAP {index+1}/{len(frame_ids)}',flush=True)
    rows=[]
    for fid in frame_ids:
        for row in read_csv(parts/f'{fid}.csv'):
            for key in ('tp','tn','fp','fn'):row[key]=int(row[key])
            row['threshold']=float(row['threshold']);rows.append(row)
    atomic_csv(out/'map_per_frame.csv',rows)
    summary=aggregate_counts(rows)
    # Report both pixel-pooled and per-frame-macro metrics; the two are not identical.
    from radial_tiv.map_metrics import _rates
    for item in summary:
        subset=[r for r in rows if r['grid']==item['grid'] and
            r['projection']==item['projection'] and r['threshold']==item['threshold'] and
            r['outside']==item['outside']]
        for metric in ('iou_free','f1_occ','iou_occ','false_free_rate','false_occupied_rate'):
            values=[_rates(r)[metric] for r in subset]
            item[metric+'_macro']=float(np.mean([v for v in values if v is not None])) if any(v is not None for v in values) else None
    atomic_csv(out/'map_summary.csv',summary)
    # Paper-aligned compact U-Net metrics only; official FFT-RadNet baseline requires
    # independent external outputs under an identical test split.
    full=[r for r in summary if r['grid']=='polar_full' and abs(r['threshold']-.5)<1.e-9]
    near=[r for r in summary if r['grid']=='polar_near_0_50m' and abs(r['threshold']-.5)<1.e-9]
    if len(full)==1 and len(near)==1:
        atomic_csv(out/'table_I_new.csv',[{'method':method_name,
            'n_frames':full[0]['n_frames'],
            'iou_free_full_macro':full[0]['iou_free_macro'],
            'iou_free_full_micro':full[0]['iou_free'],
            'iou_free_0_50m_macro':near[0]['iou_free_macro'],
            'iou_free_0_50m_micro':near[0]['iou_free'],
            'f1_occupied_full_macro':full[0]['f1_occ_macro'],
            'f1_occupied_full_micro':full[0]['f1_occ'],
            'false_free_full':full[0]['false_free_rate'],
            'false_occupied_full':full[0]['false_occupied_rate']}])
    return summary
