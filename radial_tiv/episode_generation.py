"""R3: vehicle-start-valid, GT-connected, sequence-balanced static episodes.

GT labels are used ONLY to construct a controlled/oracle-assisted diagnostic
benchmark. These are not deployable endpoint choices. Frames failing selection
criteria are logged/rejected; there is NEVER a fixed start/goal fallback.
"""
from collections import Counter, defaultdict, deque
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import binary_erosion
from .io import atomic_csv, atomic_json, sha_file
from .benchmark import load_maps
from .geometry import project_occupancy
from .planning import connectivity
from .revision import geometry_from

EPISODE_POLICY_VERSION = 'r3_vehicle_valid_no_fallback_v1'


def candidate_centres(gt_blocked, geom, *, length_m=4.5, width_m=1.8, margin_m=0.0):
    """Centres whose complete axis-aligned (yaw=0) rectangular footprint is free.

    Binary erosion uses an *overapproximation* of the rectangle by covered
    cells. This prevents selecting an obviously invalid initial footprint.
    GT contains blocked out-of-FOV cells, so this also enforces full coverage.
    """
    if min(length_m,width_m,geom.resolution)<=0 or margin_m<0:
        raise ValueError('Invalid vehicle footprint/margin')
    half_x=length_m/2+margin_m
    half_y=width_m/2+margin_m
    n_x=int(np.ceil((half_x + geom.resolution/2)/geom.resolution))
    n_y=int(np.ceil((half_y + geom.resolution/2)/geom.resolution))
    structure=np.ones((2*n_y+1,2*n_x+1),dtype=bool)
    return binary_erosion(~np.asarray(gt_blocked,dtype=bool),structure=structure,border_value=0)


def select_endpoints(gt_cart, geom, rng, settings, used_pairs=None):
    """Return two GT-connected, footprint-valid locations without relocation."""
    blocked=np.asarray(gt_cart)>=.5
    valid=candidate_centres(blocked,geom,
        length_m=settings['vehicle_length_m'],width_m=settings['vehicle_width_m'],
        margin_m=settings['footprint_margin_m'])
    x,y=geom.coords()
    sy=settings['start_abs_y_max_m']; gy=settings['goal_abs_y_max_m']
    sx0,sx1=settings['start_x_m'];gx0,gx1=settings['goal_x_m']
    start_cells=np.argwhere(valid & (x>=sx0)&(x<=sx1)&(np.abs(y)<=sy))
    goal_cells=np.argwhere(valid & (x>=gx0)&(x<=gx1)&(np.abs(y)<=gy))
    if not len(start_cells):return None,'no_vehicle_valid_start'
    if not len(goal_cells):return None,'no_vehicle_valid_goal'
    lab=connectivity(blocked)
    # Only sample paired cells in the same GT-connected component.
    # Prefer diversity across positions rather than the same fallback pair.
    rng.shuffle(start_cells)
    # A limited proposal count is a performance choice, not permission to invent endpoints.
    for s in start_cells[:int(settings['max_start_proposals'])]:
        component=lab[tuple(s)]
        goals=goal_cells[lab[goal_cells[:,0],goal_cells[:,1]]==component]
        if not len(goals):continue
        distances=np.hypot(
            (goals[:,1]-s[1])*geom.resolution,
            (goals[:,0]-s[0])*geom.resolution)
        targets=goals[distances>=float(settings['min_start_goal_distance_m'])]
        if not len(targets):continue
        rng.shuffle(targets)
        for g in targets[:50]:
            key=(int(s[0]),int(s[1]),int(g[0]),int(g[1]))
            if used_pairs is None or key not in used_pairs:
                return (tuple(s),tuple(g)),'accepted' 
    return None,'no_connected_pair_with_min_separation'


def settings_from(cfg):
    d=dict(cfg.get('episode_generation',{}))
    defaults={
        'start_x_m':[7.,18.], 'goal_x_m':[20.,37.],
        'start_abs_y_max_m':10., 'goal_abs_y_max_m':12.,
        'vehicle_length_m':4.5,'vehicle_width_m':1.8,
        'footprint_margin_m':0.0,
        'min_start_goal_distance_m':10.,'max_start_proposals':150,
        'balance_by_sequence':True,
    }
    defaults.update(d)
    if defaults['balance_by_sequence'] is not True:
        raise ValueError('R3 requires balance_by_sequence=True; use a separately labelled protocol for other sampling')
    if defaults['start_x_m'][0]>=defaults['start_x_m'][1] or defaults['goal_x_m'][0]>=defaults['goal_x_m'][1]:
        raise ValueError('Episode x-range invalid')
    if defaults['min_start_goal_distance_m']<=0:raise ValueError('Minimum distance must be positive')
    return defaults


def generate(cfg,predictions,out,n=300,seed=2026,assumed_speed=None):
    out=Path(out);predictions=Path(predictions)
    if out.exists():
        raise FileExistsError(f'{out} already exists. Never overwrite a frozen episode manifest; use a new path.')
    stale_sidecar=out.with_suffix('.json')
    # A crash between atomic metadata and atomic CSV writing can leave only
    # the sidecar. Allow deterministic regeneration only with identical inputs.
    old_sidecar=json.loads(stale_sidecar.read_text(encoding='utf8')) if stale_sidecar.exists() else None
    if n<1:raise ValueError('n must be positive')
    proto=predictions/'_protocol.json'
    if not proto.is_file():raise ValueError('Prediction cache provenance missing')
    files=sorted(predictions.glob('*.npz'))
    if len(files)<n:raise ValueError(f'Requested {n} unique frames; only {len(files)} prediction NPZ files')
    opts=settings_from(cfg)
    if old_sidecar is not None:
        required={'policy_version':EPISODE_POLICY_VERSION,'n':int(n),'seed':int(seed),
                  'prediction_protocol_sha256':sha_file(proto),
                  'assumed_speed_mps':assumed_speed,'settings':opts,
                  'code_sha256':sha_file(Path(__file__))}
        if any(old_sidecar.get(k)!=v for k,v in required.items()):
            raise RuntimeError('Orphaned episode metadata has different protocol. Use a NEW output root.')
    rng=np.random.default_rng(int(seed))
    groups=defaultdict(list)
    metadata={}
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            seq=str(z['sequence_id'].item()) if 'sequence_id' in z.files else ''
            diff=int(z['difficulty']) if 'difficulty' in z.files else None
        if not seq:raise ValueError(f'{path}: missing sequence_id; cannot balance by sequence')
        groups[seq].append(path)
        metadata[path.stem]=(seq,diff)
    if len(groups)<2:
        raise ValueError('Only one sequence detected. This cannot support robust sequence-level uncertainty.')
    for seq,arr in groups.items():rng.shuffle(arr)
    order=deque(sorted(groups))
    q={key:deque(vals) for key,vals in groups.items()}
    geom=geometry_from(cfg)
    selected=[];attempts=[];used_pairs=set()
    while order and len(selected)<n:
        seq=order.popleft()
        if not q[seq]:continue
        path=q[seq].popleft()
        if q[seq]:order.append(seq)
        _,gt,speed=load_maps(path)
        gt_cart,_=project_occupancy(gt,geom,'bilinear','occupied')
        pair,status=select_endpoints(gt_cart,geom,rng,opts,used_pairs)
        attempts.append({'frame_id':path.stem,'sequence_id':seq,
            'difficulty':metadata[path.stem][1],'status':status})
        if pair is None:continue
        s,g=pair
        used_pairs.add((int(s[0]),int(s[1]),int(g[0]),int(g[1])))
        sx,sy=geom.from_cell(*s);gx,gy=geom.from_cell(*g)
        used_speed=speed if speed is not None else assumed_speed
        selected.append({'episode_id':f'r3_{len(selected):05d}',
             'frame_id':path.stem,'start_x_m':sx,'start_y_m':sy,
             'goal_x_m':gx,'goal_y_m':gy,'start_yaw_rad':0.,'goal_yaw_rad':0.,
             'start_goal_distance_m':float(np.hypot(gx-sx,gy-sy)),
             'speed_mps':'' if used_speed is None else used_speed,
             'speed_origin':'recorded' if speed is not None else ('assumed' if assumed_speed is not None else 'missing'),
             'endpoint_protocol':'GT_connected_vehicle_footprint_valid_no_relocation',
             'fallback_endpoints':0,'start_relocation_m':0.,'goal_relocation_m':0.,
             'sequence_id':seq,'difficulty':metadata[path.stem][1]})
    # Even when insufficient valid episodes, preserve diagnostic reject reasons.
    diagnostic=out.with_name(out.stem+'_selection_audit.csv')
    atomic_csv(diagnostic,attempts)
    summary={'policy_version':EPISODE_POLICY_VERSION,'seed':int(seed),'n_requested':int(n),
        'n_selected':len(selected),'n_attempted':len(attempts),
        'n_rejected':len(attempts)-len(selected),'n_distinct_endpoint_pairs':len(used_pairs),
        'reject_reasons':dict(Counter(a['status'] for a in attempts if a['status']!='accepted')),
        'sequence_counts':dict(Counter(e['sequence_id'] for e in selected)),
        'difficulty_counts':{str(k):v for k,v in Counter(e['difficulty'] for e in selected).items()},
        'selection_uses_ground_truth':True,'requires_vehicle_valid_yaw_rad':0.,
        'n':int(n),'prediction_protocol_sha256':sha_file(proto),
        'assumed_speed_mps':assumed_speed,'settings':opts,
        'code_sha256':sha_file(Path(__file__)),
        'warning':'New oracle-assisted, GT-validated episodes, NOT the manuscript original 300 or a deployable planning policy.'}
    atomic_json(out.with_name(out.stem+'_selection_report.json'),summary)
    if len(selected)!=n:
        raise RuntimeError(f'Only {len(selected)}/{n} valid episodes found; see {diagnostic} and selection_report.json. '
                           'Do NOT fill with fixed fallback or duplicate frames. Adjust and document criteria or collect more scenes.')
    # Freeze meta before CSV; do not expose a usable partial episode set on failure.
    if old_sidecar is not None and old_sidecar!=summary:
        raise RuntimeError('Regenerated episode metadata differs after interruption. Refuse to mix results.')
    atomic_json(out.with_suffix('.json'),summary)
    atomic_csv(out,selected)
    return selected
