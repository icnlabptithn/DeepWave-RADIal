"""Pre-registered, GT-geometric challenge manifest independent of model outputs.

The challenge is a DIFFERENT diagnostic protocol. It is not a random sample,
not the 300 original article episodes, and not a measure of deployable endpoint
selection. Its selection may use GT geometry but NEVER predicted occupancy or
planner outcomes. Thresholds are frozen in config before evaluating a method.
"""
from __future__ import annotations
from collections import defaultdict,deque,Counter
from pathlib import Path
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from .io import atomic_csv, atomic_json, sha_file
from .episode_generation import select_endpoints,settings_from
from .benchmark import load_maps,read_episodes
from .geometry import project_occupancy
from .planning import astar_4
from .revision import geometry_from

VERSION='r4_hard_gt_structural_20261127_v1'
DEFAULT_HARD=dict(
    n=60,seed=42026,max_pair_trials_per_frame=8,
    min_direct_chord_blocked_fraction=0.08,
    min_excess_detour_ratio=0.08,
    min_near_obstacle_fraction=0.30,
    near_obstacle_distance_m=1.60,
    min_gt_vehicle_start_goal_separation_m=10.0,
    exclude_primary_frame_ids=True,
    max_per_sequence=None,
)

def check_settings(hard):
    conf={**DEFAULT_HARD,**(hard or {})}
    if int(conf['n'])<=0 or int(conf['max_pair_trials_per_frame'])<=0:raise ValueError('invalid n/trials')
    for k in ('min_direct_chord_blocked_fraction','min_excess_detour_ratio','min_near_obstacle_fraction'):
        if not 0<=float(conf[k])<=1:raise ValueError(k+' must be in [0,1]')
    if float(conf['near_obstacle_distance_m'])<=0:raise ValueError('near obstacle distance must be positive')
    return conf

def geometric_features(blocked,path,s,g,geom,conf,dist=None):
    if path is None:return None
    p=np.asarray(path,dtype=int)
    sx,sy=geom.from_cell(*s);gx,gy=geom.from_cell(*g)
    euclid=math.hypot(gx-sx,gy-sy)
    manhattan=(abs(g[0]-s[0])+abs(g[1]-s[1]))*geom.resolution
    route_len=max(0,len(path)-1)*geom.resolution
    # R3 point-agent optimum compared to Manhattan lower bound; prevents
    # classifying ordinary diagonal 4-connected stair steps as a detour.
    excess=route_len/max(manhattan,1e-10)-1
    # Sample the straight chord on the GT occupancy; endpoints themselves free.
    samples=max(2,int(math.ceil(euclid/geom.resolution))+1)
    chord=np.linspace((sx,sy),(gx,gy),samples)
    cells=[geom.to_cell(*xy) for xy in chord]
    chord_blocked=float(np.mean([bool(blocked[rc]) for rc in cells]))
    if dist is None:dist=distance_transform_edt(~blocked)*geom.resolution
    d=np.array([dist[tuple(rc)] for rc in p])
    frac=float(np.mean(d<=float(conf['near_obstacle_distance_m'])))
    result=dict(gt_path_length_m=route_len,gt_manhattan_baseline_m=manhattan,
       euclidean_distance_m=euclid,excess_detour_ratio=max(0.,excess),
       direct_chord_blocked_fraction=chord_blocked,
       gt_path_min_cell_center_clearance_m=float(d.min()),
       gt_path_near_obstacle_fraction=frac,gt_path_n_cells=len(path))
    b=chord_blocked>=float(conf['min_direct_chord_blocked_fraction'])
    t=excess>=float(conf['min_excess_detour_ratio'])
    n=frac>=float(conf['min_near_obstacle_fraction'])
    result['hard_by_chord']=int(b);result['hard_by_detour']=int(t);result['hard_by_proximity']=int(n)
    result['hard_class']=('chord_occlusion' if b else 'excess_detour' if t else
                           'near_obstacle' if n else 'not_hard')
    # Require actual geometric obstacle/detour PLUS proximity; otherwise
    # ordinary GT shortest paths can hug walls and be mislabelled hard.
    result['hard_eligible']=int((b or t) and n)
    return result

def create_hard_manifest(cfg,reference_dir,primary_csv,out_csv,conf,assumed_speed=None):
    """Attempt all available nonprimary frames; abort on insufficient hard cases.

    Deterministic, sequence-round-robin and at most 1 episode per frame.
    All rejected frame/candidate reasons are stored, even on failure.
    """
    conf=check_settings(conf);reference_dir=Path(reference_dir);out_csv=Path(out_csv)
    if out_csv.exists():raise FileExistsError('Hard manifest is frozen; never overwrite it')
    primary=read_episodes(primary_csv)
    excluded={e['frame_id'] for e in primary} if conf['exclude_primary_frame_ids'] else set()
    candidates=defaultdict(list)
    for p in sorted(reference_dir.glob('*.npz')):
        if p.stem in excluded:continue
        with np.load(p,allow_pickle=False) as z:
            seq=str(z['sequence_id'].item()) if 'sequence_id' in z.files else ''
        if not seq:raise ValueError(f'No sequence label in {p}')
        candidates[seq].append(p)
    if len(candidates)<2:raise ValueError('hard benchmark requires >=2 test sequences')
    rng=np.random.default_rng(int(conf['seed']));seqs=deque(sorted(candidates))
    for a in candidates.values():rng.shuffle(a)
    groups={seq:deque(paths) for seq,paths in candidates.items()}
    opts=settings_from(cfg)
    opts['min_start_goal_distance_m']=max(float(opts['min_start_goal_distance_m']),
                                         float(conf['min_gt_vehicle_start_goal_separation_m']))
    geom=geometry_from(cfg)
    chosen=[];audits=[];pairs=set();seq_n=Counter();selected_frames=set()
    while seqs and len(chosen)<int(conf['n']):
        seq=seqs.popleft()
        if not groups[seq]:continue
        src=groups[seq].popleft()
        if groups[seq]:seqs.append(seq)
        if conf['max_per_sequence'] is not None and seq_n[seq]>=int(conf['max_per_sequence']):
            audits.append(dict(frame_id=src.stem,sequence_id=seq,status='sequence_cap',pair_trials=0));continue
        _,gt,recorded_speed=load_maps(src)
        gt_cart,_=project_occupancy(gt,geom,'bilinear','occupied')
        blocked=gt_cart>=.5
        gt_distance=distance_transform_edt(~blocked)*geom.resolution
        last_reason='no_eligible_pair';hit=False
        for tr in range(int(conf['max_pair_trials_per_frame'])):
            pair,status=select_endpoints(gt_cart,geom,rng,opts,used_pairs=pairs)
            if pair is None:last_reason=status;break
            s,g=pair
            path=astar_4(blocked,np.zeros_like(gt_cart),s,g,geom.resolution,lambda_risk=0.)
            features=geometric_features(blocked,path,s,g,geom,conf,gt_distance)
            if features is None:last_reason='gt_unreachable';continue
            if not features['hard_eligible']:last_reason='fails_predefined_hard_thresholds';continue
            sx,sy=geom.from_cell(*s);gx,gy=geom.from_cell(*g)
            speed=recorded_speed if recorded_speed is not None else assumed_speed
            row=dict(episode_id=f'hard_{len(chosen):05d}',frame_id=src.stem,
                sequence_id=seq,start_x_m=sx,start_y_m=sy,goal_x_m=gx,goal_y_m=gy,
                start_yaw_rad=0.0,goal_yaw_rad=0.0, speed_mps='' if speed is None else speed,
                speed_origin='recorded' if recorded_speed is not None else 'assumed' if assumed_speed is not None else 'missing',
                endpoint_protocol='GT_geometric_preregistered_hard_no_relocation',
                hard_selection_uses_predictions=0,hard_selection_uses_evaluated_planner_outcomes=0,
                hard_selection_uses_GT_reference_path=1,
                **features)
            chosen.append(row);pairs.add((int(s[0]),int(s[1]),int(g[0]),int(g[1])))
            selected_frames.add(src.stem);seq_n[seq]+=1
            audits.append(dict(frame_id=src.stem,sequence_id=seq,status='accepted',pair_trials=tr+1,
                               hard_class=features['hard_class'],**{k:features[k] for k in (
                        'direct_chord_blocked_fraction','excess_detour_ratio','gt_path_near_obstacle_fraction')}))
            hit=True;break
        if not hit:audits.append(dict(frame_id=src.stem,sequence_id=seq,status=last_reason,
                                      pair_trials=int(conf['max_pair_trials_per_frame'])))
    atomic_csv(out_csv.with_name('hard_candidate_audit.csv'),audits)
    report=dict(selection_policy=VERSION,settings=conf,n_requested=int(conf['n']),
        n_selected=len(chosen),n_candidates_evaluated=len(audits),
        accepted_sequence_counts=dict(seq_n),hard_class_counts=dict(Counter(r['hard_class'] for r in chosen)),
        rejected_reasons=dict(Counter(a['status'] for a in audits if a['status']!='accepted')),
        primary_manifest_sha256=sha_file(primary_csv),reference_prediction_provenance_sha256=sha_file(reference_dir/'_protocol.json'),
        selection_uses_ground_truth=True,selection_uses_model_predictions=False,
        selection_uses_GT_reference_shortest_path=True,
        selection_uses_evaluated_planner_outcomes=False,
        note='Hard conditioned GT-geometry benchmark. NOT population prevalence or actual vehicle safety.' )
    atomic_json(out_csv.with_name('hard_selection_report.json'),report)
    if len(chosen)!=int(conf['n']):
        raise RuntimeError(f'Hard candidates only {len(chosen)}/{conf["n"]}. See hard_selection_report.json. '
          'Do not silently loosen thresholds or fill with easier scenes; preregister a new settings file and output directory.')
    if len(seq_n)<2:
        raise RuntimeError('Hard set has <2 represented sequences; do not report cluster bootstrap as generalizable')
    atomic_csv(out_csv,chosen)
    return chosen
