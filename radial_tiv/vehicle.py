"""Explicitly simplified vehicle-feasibility audit for static grid paths.

Finite rectangular footprint and a low-order kinematic bicycle with pure-pursuit
controller. It is an OFFLINE feasibility screen, not closed-loop driving safety.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .geometry import project_occupancy
from .benchmark import read_episodes,load_maps,evaluate_episodes,make_conditions
from .io import atomic_csv, read_csv, ensure_protocol,sha_file


def vehicle_config():
    return dict(length_m=4.5,width_m=1.8,wheelbase_m=2.7,max_steer_deg=30.,
                lookahead_m=3.5,tracking_speed_mps=3.,goal_tolerance_m=.5,
                dt_s=.05,max_duration_s=45.,max_tracking_error_m=1.5)


def footprint_intersects(blocked, geom, px, py, yaw, length=4.5, width=1.8):
    """Raster-conservative cell-intersection check for an oriented rectangle.

    Occupancy is read on grid-cell centres with dilation by the half diagonal
    to ensure cells intersecting the vehicle boundary are not ignored. The
    resulting flag can have false positives and is not a polygon exact SAT.
    """
    if length<=0 or width<=0:raise ValueError('Vehicle dimensions must be positive')
    radius=.5*np.hypot(length,width)+geom.resolution
    cols=int(np.floor((px-geom.x_min)/geom.resolution))
    rows=int(np.floor((py-geom.y_min)/geom.resolution))
    dx=int(np.ceil(radius/geom.resolution))+1
    rlo,rhi=rows-dx,rows+dx+1;clo,chi=cols-dx,cols+dx+1
    # A bounding CIRCLE outside the map does not imply the rotated rectangle
    # itself is outside; check actual oriented vehicle corners instead.
    cy,sy=np.cos(yaw),np.sin(yaw)
    corners=[(px+cy*u-sy*v,py+sy*u+cy*v) for u in (-length/2,length/2)
             for v in (-width/2,width/2)]
    outside=any(a<geom.x_min or a>geom.x_max or b<geom.y_min or b>geom.y_max
                for a,b in corners)
    rlo=max(0,rlo);rhi=min(blocked.shape[0],rhi)
    clo=max(0,clo);chi=min(blocked.shape[1],chi)
    if rhi<=rlo or chi<=clo:return True,True
    rr,cc=np.mgrid[rlo:rhi,clo:chi]
    xx=geom.x_min+(cc+.5)*geom.resolution-px
    yy=geom.y_min+(rr+.5)*geom.resolution-py
    cy,sy=np.cos(yaw),np.sin(yaw)
    u=cy*xx+sy*yy;v=-sy*xx+cy*yy
    margin=.5*np.sqrt(2.)*geom.resolution
    inside=(np.abs(u)<=length/2+margin)&(np.abs(v)<=width/2+margin)
    return bool(np.any(blocked[rlo:rhi,clo:chi]&inside) or outside),bool(outside)


def path_xy(path,geom):
    return np.asarray([geom.from_cell(*rc) for rc in path],dtype=float)


def footprint_path_audit(path,gt_blocked,geom,car, initial_yaw=None):
    if not path:return dict(static_footprint_collision=None,static_oob=None,static_first_collision_idx=None)
    xy=path_xy(path,geom)
    bad=False;oob=False;first=None
    for k,(px,py) in enumerate(xy):
        p1=xy[min(k+1,len(xy)-1)]-xy[max(k-1,0)]
        yaw=(float(initial_yaw) if k==0 and initial_yaw is not None else
             float(np.arctan2(p1[1],p1[0])) if np.linalg.norm(p1)>0 else 0.)
        hit,out=footprint_intersects(gt_blocked,geom,px,py,yaw,
                       car['length_m'],car['width_m'])
        if hit and first is None:first=k
        bad|=hit;oob|=out
    return dict(static_footprint_collision=int(bad),static_oob=int(oob),
                static_first_collision_idx=first)


def pure_pursuit_audit(path,gt_blocked,geom,car, speed_mps=None, initial_yaw=None):
    """Constant-speed bicycle; does not model acceleration, tire dynamics or perception delay."""
    if not path:return dict(tracker_reached=None,tracker_footprint_collision=None,
         tracker_oob=None,tracker_max_error_m=None,tracker_mean_error_m=None,
         tracker_duration_s=None,tracker_max_steer_deg=None,tracker_steps=0,
         tracker_steer_saturation_steps=0,tracker_within_error_limit=None)
    points=path_xy(path,geom)
    speed=float(car['tracking_speed_mps'] if speed_mps is None else speed_mps)
    if speed<=0:raise ValueError('Vehicle tracking speed must be positive')
    if len(points)<2:return dict(tracker_reached=1,tracker_footprint_collision=0,
         tracker_oob=0,tracker_max_error_m=0.,tracker_mean_error_m=0.,
         tracker_duration_s=0.,tracker_max_steer_deg=0.,tracker_steps=0,
         tracker_steer_saturation_steps=0,tracker_within_error_limit=1)
    tree=cKDTree(points)
    x,y=points[0];d=points[1]-points[0]
    yaw=float(initial_yaw) if initial_yaw is not None else float(np.arctan2(d[1],d[0]))
    dt=min(float(car['dt_s']),.5*geom.resolution/speed)
    steps=int(np.ceil(float(car['max_duration_s'])/dt))
    if steps>20000:raise ValueError('Tracking too fine/long; reduce maximum duration')
    maxsteer=np.deg2rad(car['max_steer_deg']);wheelbase=float(car['wheelbase_m'])
    look=float(car['lookahead_m']);goal_tol=float(car['goal_tolerance_m'])
    if min(wheelbase,look,goal_tol)<=0:raise ValueError('Invalid bicycle parameters')
    max_error=0.;sum_error=0.;collision=False;oob=False;maxdelta=0.;reached=False;saturated_steps=0
    pointer=0;executed=0
    for k in range(steps):
        executed=k+1
        e,idx=tree.query([x,y]);max_error=max(max_error,float(e));sum_error+=float(e)
        # Check the full footprint BEFORE accepting a goal/reached state.
        hit,out=footprint_intersects(gt_blocked,geom,x,y,yaw,car['length_m'],car['width_m'])
        collision|=hit;oob|=out
        if np.hypot(x-points[-1,0],y-points[-1,1])<=goal_tol:
            reached=True;break
        pointer=max(pointer,int(idx))
        target_idx=pointer
        while target_idx<len(points)-1 and np.hypot(*(points[target_idx]-[x,y]))<look:
            target_idx+=1
        tx,ty=points[target_idx]
        alpha=float(np.arctan2(ty-y,tx-x)-yaw)
        alpha=(alpha+np.pi)%(2*np.pi)-np.pi
        desired=float(np.arctan2(2.*wheelbase*np.sin(alpha),look))
        delta=float(np.clip(desired,-maxsteer,maxsteer))
        maxdelta=max(maxdelta,abs(delta))
        saturated_steps+=int(abs(desired)>=maxsteer-1.e-7)
        # Constant steering and velocity over a time step.
        x+=speed*np.cos(yaw)*dt;y+=speed*np.sin(yaw)*dt
        yaw+=speed/wheelbase*np.tan(delta)*dt
    return dict(tracker_reached=int(reached),tracker_footprint_collision=int(collision),
        tracker_oob=int(oob),tracker_max_error_m=float(max_error),
        tracker_mean_error_m=float(sum_error/max(1,executed)),
        tracker_duration_s=float(dt*executed),
        tracker_max_steer_deg=float(np.rad2deg(maxdelta)),tracker_steps=executed,
        tracker_steer_saturation_steps=saturated_steps,
        tracker_within_error_limit=int(max_error<=float(car['max_tracking_error_m'])))


def vehicle_audit(cfg,predictions,episodes_csv,out,endpoint_mode='gt',car=None,
                  assumed_speed=None,tracking_speed_mps=None):
    out=Path(out);episodes=read_episodes(episodes_csv)
    car={**vehicle_config(),**(car or {})}
    if tracking_speed_mps is not None:car['tracking_speed_mps']=float(tracking_speed_mps)
    prov=Path(predictions)/'_protocol.json'
    if not prov.exists():raise ValueError('Predictions provenance missing')
    ensure_protocol(out,{'car':car,'episode_sha':sha_file(episodes_csv),
        'prediction_prov_sha':sha_file(prov),'endpoint_mode':endpoint_mode,
        'assumed_planner_speed':assumed_speed,
        'vehicle_code_sha256':sha_file(Path(__file__)),
        'benchmark_code_sha256':sha_file(Path(__file__).parent/'benchmark.py')})
    parts=out/'episode_parts';parts.mkdir(exist_ok=True)
    from .revision import geometry_from
    geometry=geometry_from(cfg)
    conditions=[c for c in make_conditions(inflation_radius_m=cfg['ablations'].get('inflation_radius_m',1.))
                if (c['suite']=='main' and c['policy'] in ('pred_astar','pointwise','density','speed')) or
                   (c['suite']=='projection' and c['policy']=='density') or
                   (c['suite']=='inflation' and c['policy'] in ('hard_inflation','clearance'))]
    ids=lambda conditions: {f"{c['suite']}|{c['projection']}|{c['policy']}" for c in conditions}
    for n,episode in enumerate(episodes):
        path=parts/(episode['episode_id']+'.csv')
        if path.exists():
            old=read_csv(path)
            if len(old)==len(conditions) and {x.get('condition_id','') for x in old}==ids(conditions):continue
            raise RuntimeError(f'Incomplete vehicle audit {path}')
        row=evaluate_episodes([episode],predictions,geometry,conditions,
                     endpoint_mode=endpoint_mode,fixed_speed_mps=assumed_speed,
                     return_paths=True)
        _,gt,_=load_maps(Path(predictions)/(episode['frame_id']+'.npz'))
        gt_cart,_=project_occupancy(gt,geometry,'bilinear','occupied')
        gt_blocked=gt_cart>=.5
        result=[]
        for r in row:
            cells=r.pop('path_cells')
            yaw=float(episode.get('start_yaw_rad',0.) or 0.)
            sxy=(float(episode['start_x_m']),float(episode['start_y_m']))
            initial_hit,initial_oob=footprint_intersects(gt_blocked,geometry,*sxy,yaw,
                                     car['length_m'],car['width_m'])
            static=footprint_path_audit(cells,gt_blocked,geometry,car,initial_yaw=yaw)
            dynamic=pure_pursuit_audit(cells,gt_blocked,geometry,car,initial_yaw=yaw)
            vehicle_success=int(bool(cells) and not initial_hit and
                not static['static_footprint_collision'] and
                not dynamic['tracker_footprint_collision'] and
                bool(dynamic['tracker_reached']) and
                bool(dynamic['tracker_within_error_limit']))
            result.append({'episode_id':episode['episode_id'],'frame_id':episode['frame_id'],
                 'sequence_id':episode.get('sequence_id',''),'policy':r['policy'],
                 'suite':r['suite'],'projection':r['projection'],
                 'condition_id':f"{r['suite']}|{r['projection']}|{r['policy']}",
                 'speed_planner_mps':r['speed_mps'],'speed_tracker_mps':car['tracking_speed_mps'],
                 'failed':r['failed'],'point_path_collision':r['collision'],
                 'initial_yaw_rad':yaw,'initial_pose_valid_gt':int(not initial_hit),
                 'initial_pose_outside_gt_map':int(initial_oob),
                 'vehicle_safe_success':vehicle_success,
                 'path_length_m':r['path_length_m'],'path_turns_90deg':r['path_90deg_turns'],
                 'min_gt_point_clearance_m':r['min_gt_center_clearance_m'],
                 'wheelbase_m':car['wheelbase_m'],'max_steer_deg':car['max_steer_deg'],
                 'min_turn_radius_m':float(car['wheelbase_m']/np.tan(np.deg2rad(car['max_steer_deg']))),
                 **static,**dynamic})
        atomic_csv(path,result)
        if n%10==0:print('VEHICLE',n+1,'/',len(episodes),flush=True)
    rows=[]
    for ep in episodes:rows.extend(read_csv(parts/(ep['episode_id']+'.csv')))
    atomic_csv(out/'vehicle_per_episode.csv',rows)
    summaries=[]
    for variant in sorted(set(r['condition_id'] for r in rows)):
        group=[r for r in rows if r['condition_id']==variant]
        pol=group[0]['policy']
        valid=[r for r in group if r['failed']=='0']
        count=lambda field:sum(int(r[field]) for r in valid)
        summaries.append(dict(condition_id=variant,suite=group[0]['suite'],
            projection=group[0]['projection'],policy=pol,n=len(group),returned=len(valid),
            initial_pose_valid_n=sum(int(r['initial_pose_valid_gt']) for r in group),
            initial_pose_invalid_n=sum(1-int(r['initial_pose_valid_gt']) for r in group),
            vehicle_safe_success_n=sum(int(r['vehicle_safe_success']) for r in group),
            vehicle_safe_success_pct=100*sum(int(r['vehicle_safe_success']) for r in group)/len(group),
            static_footprint_collisions=count('static_footprint_collision'),
            tracker_reached=count('tracker_reached'),
            tracker_footprint_collisions=count('tracker_footprint_collision'),
            tracker_within_error_limit=count('tracker_within_error_limit'),
            total_steering_saturation_steps=count('tracker_steer_saturation_steps'),
            tracker_max_error_m_mean=float(np.mean([float(r['tracker_max_error_m']) for r in valid])) if valid else None,
            speed_tracker_mps=car['tracking_speed_mps'],
            note='Static finite footprint and low-order bicycle OFFLINE check only'))
    atomic_csv(out/'vehicle_summary.csv',summaries)
    return summaries
