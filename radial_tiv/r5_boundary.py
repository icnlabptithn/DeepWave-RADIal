"""R5 boundary-exposure diagnostic set; GT-only and selected before R5 evaluation.

IMPORTANT: thresholds were motivated by post-R4 diagnostics on these test
sequences. This is an exploratory *conditioned* analysis, NOT a new holdout
and not evidence of out-of-distribution generalization.
"""
from __future__ import annotations
from collections import Counter,defaultdict,deque
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from .benchmark import read_episodes,load_maps
from .geometry import project_occupancy
from .episode_generation import select_endpoints,settings_from
from .planning import astar_4
from .revision import geometry_from
from .io import atomic_csv,atomic_json,sha_file

VERSION='r5_boundary_GT_exploratory_v1'

def prepare(cfg, reference, primary, output, settings):
    reference=Path(reference);primary=Path(primary);output=Path(output)
    if output.exists():raise FileExistsError('Manifest is immutable: '+str(output))
    n=int(settings['n']);seed=int(settings['selection_seed']);trials=int(settings['max_pair_trials_per_frame'])
    dmax=float(settings['near_obstacle_distance_m']);frac=float(settings['min_near_fraction'])
    if n<1 or trials<1 or dmax<=0 or not 0<=frac<=1:raise ValueError('Invalid selection settings')
    forbid={e['frame_id'] for e in read_episodes(primary)}
    grouped=defaultdict(list)
    for f in sorted(reference.glob('*.npz')):
        if f.stem in forbid:continue
        with np.load(f,allow_pickle=False) as data:
            seq=str(data['sequence_id'].item()) if 'sequence_id' in data.files else ''
        if not seq:raise ValueError('Missing sequence_id in '+str(f))
        grouped[seq].append(f)
    if len(grouped)<2:raise RuntimeError('Need >=2 distinct test sequences')
    rng=np.random.default_rng(seed)
    for files in grouped.values():rng.shuffle(files)
    q={s:deque(x) for s,x in grouped.items()};rr=deque(sorted(q))
    geom=geometry_from(cfg);options=settings_from(cfg);used=set();accepted=[];audits=[];counts=Counter()
    while rr and len(accepted)<n:
        seq=rr.popleft();source=q[seq].popleft()
        if q[seq]:rr.append(seq)
        _,gt,recorded=load_maps(source)
        map_occ,_=project_occupancy(gt,geom,'bilinear','occupied');blocked=map_occ>=.5
        dt=distance_transform_edt(~blocked)*geom.resolution
        reason='no_qualifying_boundary_path';record=None
        for k in range(trials):
            pair,status=select_endpoints(map_occ,geom,rng,options,used_pairs=used)
            if pair is None:reason=status;break
            start,goal=pair
            path=astar_4(blocked,np.zeros_like(map_occ),start,goal,geom.resolution,lambda_risk=0.)
            if not path:reason='GT_disconnected';continue
            clearances=np.asarray([dt[tuple(z)] for z in path]);near=float(np.mean(clearances<=dmax))
            if near<frac:continue
            sx,sy=geom.from_cell(*start);gx,gy=geom.from_cell(*goal)
            record=dict(episode_id=f'boundary_{len(accepted):05d}',frame_id=source.stem,sequence_id=seq,
                        start_x_m=sx,start_y_m=sy,goal_x_m=gx,goal_y_m=gy,
                        start_yaw_rad=0.,goal_yaw_rad=0.,speed_mps='' if recorded is None else recorded,
                        endpoint_protocol='GT_connected_vehicle_start_valid_no_relocation',
                        near_fraction=near,min_gt_center_clearance_m=float(np.min(clearances)),
                        gt_reference_distance_m=(len(path)-1)*geom.resolution,
                        selection_GT_only=1,selection_planner_outcomes_used=0)
            accepted.append(record);used.add((start[0],start[1],goal[0],goal[1]));counts[seq]+=1
            reason='accepted';break
        audits.append(dict(frame_id=source.stem,sequence_id=seq,status=reason,trials=k+1,
                           near_fraction=None if record is None else record['near_fraction']))
    audit_path=output.with_name('boundary_selection_audit.csv')
    report_path=output.with_name('boundary_selection_report.json')
    atomic_csv(audit_path,audits)
    report=dict(protocol=VERSION,selection_settings=settings,requested=n,accepted=len(accepted),
                candidate_frames=len(audits),accepted_sequences=dict(counts),
                rejection_reasons=dict(Counter(x['status'] for x in audits if x['status']!='accepted')),
                primary_sha256=sha_file(primary),prediction_reference_sha256=sha_file(reference/'_protocol.json'),
                important_limit='Post-R4 GT-geometry-conditioned exploratory set; NOT an independent holdout; same test sequences.',
                no_adjustment_after_evaluation=True)
    atomic_json(report_path,report)
    if len(accepted)<n:raise RuntimeError(f'Only {len(accepted)}/{n} boundary episodes; report saved. Use another documented protocol, do not pad.')
    if len(counts)<2:raise RuntimeError('Selected set covers <2 sequences')
    atomic_csv(output,accepted)
    return accepted
