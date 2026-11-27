"""R4 independent geometric verification of R3 vehicle audit.

Occupancy is a union of closed, axis-aligned Cartesian squares. A physical
vehicle is an oriented rectangle centred on the configured reference pose.
SAT tests all 4 separating axes exactly (to floating point tolerance). This
is a *static label-map* test, not a physical collision probability.

Subsampled sweeps are explicitly approximate between sample instants and do
not certify continuous-time collision freedom. All counts refer to tested
poses, and all tracker assumptions are reported.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial import cKDTree
from .vehicle import footprint_intersects, path_xy

VERSION='r4_exact_SAT_subsampled_v1'


def exact_rectangle_grid_hit(blocked, geom, x, y, yaw, length=4.5, width=1.8, eps=1e-10):
    """Exact SAT of oriented rectangle against occupied square grid cells.

    Return (collision, map_out_of_bounds, n_intersected_occupied_squares).
    Touching a closed occupied cell boundary is counted as collision.
    A vehicle corner outside map bounds is counted as collision (unknown).
    """
    blocked=np.asarray(blocked,dtype=bool)
    if blocked.ndim!=2 or min(length,width,geom.resolution)<=0:
        raise ValueError('Invalid collision input')
    x=float(x);y=float(y);yaw=float(yaw)
    if not all(map(np.isfinite,(x,y,yaw))):raise ValueError('Nonfinite vehicle pose')
    c,s=math.cos(yaw),math.sin(yaw)
    hl,hw=length/2.,width/2.
    corners=[(x+c*u-s*v,y+s*u+c*v) for u in (-hl,hl) for v in (-hw,hw)]
    oob=any(not (geom.x_min-eps<=xx<=geom.x_max+eps and
                     geom.y_min-eps<=yy<=geom.y_max+eps) for xx,yy in corners)
    if oob:return True,True,0
    # First cull by the exact rectangle's axis-aligned bounding box.
    lowx,maxx=min(v[0] for v in corners),max(v[0] for v in corners)
    lowy,maxy=min(v[1] for v in corners),max(v[1] for v in corners)
    c0=max(0,int(math.floor((lowx-geom.x_min)/geom.resolution)))
    c1=min(blocked.shape[1],int(math.floor((maxx-geom.x_min)/geom.resolution))+1)
    r0=max(0,int(math.floor((lowy-geom.y_min)/geom.resolution)))
    r1=min(blocked.shape[0],int(math.floor((maxy-geom.y_min)/geom.resolution))+1)
    if r0>=r1 or c0>=c1:return False,False,0
    rr,cc=np.where(blocked[r0:r1,c0:c1])
    if not len(rr):return False,False,0
    dx=geom.x_min+(cc+c0+.5)*geom.resolution-x
    dy=geom.y_min+(rr+r0+.5)*geom.resolution-y
    square_half=geom.resolution/2.
    # SAT: rectangle axes (c,s),(-s,c), and grid x/y axes.
    proj_forward=np.abs(dx*c+dy*s)
    proj_lateral=np.abs(-dx*s+dy*c)
    square_proj=square_half*(abs(c)+abs(s))
    hit=(proj_forward<=hl+square_proj+eps)&(proj_lateral<=hw+square_proj+eps)
    hit&=(np.abs(dx)<=hl*abs(c)+hw*abs(s)+square_half+eps)
    hit&=(np.abs(dy)<=hl*abs(s)+hw*abs(c)+square_half+eps)
    n=int(np.count_nonzero(hit))
    return bool(n),False,n


def _wrap(angle):return (angle+math.pi)%(2*math.pi)-math.pi


def waypoint_yaws(points, initial_yaw):
    """Diagnostic tangent yaw: interpolation at geometric corners is NOT a vehicle solution."""
    pts=np.asarray(points,dtype=float)
    if not len(pts):return []
    if len(pts)==1:return [float(initial_yaw)]
    steps=np.diff(pts,axis=0)
    bearing=[math.atan2(dy,dx) for dx,dy in steps]
    out=[float(initial_yaw)]
    for i in range(1,len(pts)-1):
        out.append(bearing[i-1]+.5*_wrap(bearing[i]-bearing[i-1]))
    out.append(bearing[-1]);return out


def path_vehicle_audit(path, blocked, geom, car, initial_yaw=0., sweep_step_m=None):
    """Compare R3 raster and exact SAT at waypoints; test interpolated poses."""
    empty=dict(returned=0,r3_raster_waypoint_hit=None,exact_waypoint_hit=None,
        exact_swept_hit=None,exact_swept_oob=None,r3_vs_exact_waypoint_disagree=None,
        first_waypoint_hit_idx=None,first_swept_hit_segment=None,
        waypoint_test_n=0,sweep_test_n=0)
    if not path:return empty
    xy=path_xy(path,geom)
    yaws=waypoint_yaws(xy,initial_yaw)
    legacy_hits=[];exact_hits=[];exact_oob=[]
    for (x,y),yaw in zip(xy,yaws):
        a,_=footprint_intersects(blocked,geom,x,y,yaw,car['length_m'],car['width_m'])
        b,o,_=exact_rectangle_grid_hit(blocked,geom,x,y,yaw,car['length_m'],car['width_m'])
        legacy_hits.append(a);exact_hits.append(b);exact_oob.append(o)
    first=next((i for i,h in enumerate(exact_hits) if h),None)
    step=float(sweep_step_m if sweep_step_m is not None else geom.resolution/2.)
    if not 0<step<=geom.resolution:raise ValueError('sweep_step_m must be (0,resolution]')
    hit_any=any(exact_hits);oob_any=any(exact_oob)
    first_seg=0 if first==0 else None
    tests=0
    # Assess every line segment and yaw interpolation; not a kinematic execution.
    for j in range(len(xy)-1):
        distance=float(np.linalg.norm(xy[j+1]-xy[j]));n=max(1,int(math.ceil(distance/step)))
        for k in range(1,n):
            t=k/n
            x,y=xy[j]*(1-t)+xy[j+1]*t
            yaw=yaws[j]+_wrap(yaws[j+1]-yaws[j])*t
            b,o,_=exact_rectangle_grid_hit(blocked,geom,x,y,yaw,car['length_m'],car['width_m'])
            tests+=1
            if b and first_seg is None:first_seg=j
            hit_any|=b;oob_any|=o
    if first_seg is None and first is not None:first_seg=max(0,first-1)
    return dict(returned=1,r3_raster_waypoint_hit=int(any(legacy_hits)),
        exact_waypoint_hit=int(any(exact_hits)),exact_swept_hit=int(hit_any),
        exact_swept_oob=int(oob_any),r3_vs_exact_waypoint_disagree=int(any(legacy_hits)!=any(exact_hits)),
        first_waypoint_hit_idx=first,first_swept_hit_segment=first_seg,
        waypoint_test_n=len(xy),sweep_test_n=len(xy)+tests)


def pure_pursuit_exact(path, blocked, geom, car, initial_yaw=0., speed_mps=None, trace=False):
    """Offline bicycle simulation. Pose is vehicle rectangle centre throughout.

    This simplified vehicle-centre bicycle is diagnostic only: not a validated
    vehicle dynamics model. Collision is SAT-tested per integration step;
    the step spatial length is <= resolution/2, not a continuous guarantee.
    """
    out=dict(tracker_reached=None,tracker_exact_collision=None,
        tracker_oob=None,tracker_max_error_m=None,tracker_mean_error_m=None,
        tracker_duration_s=None,tracker_max_steer_deg=None,tracker_steps=0,
        tracker_steer_saturation_steps=0,tracker_within_error_limit=None,
        tracker_termination='no_path',tracker_collision_step=None)
    if not path:return (out,[]) if trace else out
    points=path_xy(path,geom);speed=float(speed_mps if speed_mps is not None else car['tracking_speed_mps'])
    if speed<=0:raise ValueError('tracking speed must be positive')
    x,y=map(float,points[0]);yaw=float(initial_yaw)
    tree=cKDTree(points)
    maxsteer=math.radians(float(car['max_steer_deg']))
    wheelbase=float(car['wheelbase_m']);look=float(car['lookahead_m'])
    goal_tol=float(car['goal_tolerance_m']);dt=min(float(car['dt_s']),geom.resolution/(2*speed))
    if min(wheelbase,look,goal_tol,dt)<=0:raise ValueError('invalid bicycle settings')
    max_steps=int(math.ceil(float(car['max_duration_s'])/dt))
    if max_steps>50000:raise ValueError('excessive tracking step count')
    max_error=0.;total_error=0.;max_delta=0.;sat=0;pidx=0;steps=0;hit_step=None
    reached=False;hit=False;oob=False;history=[];why='timeout'
    for k in range(max_steps+1):
        err,idx=tree.query([x,y]);err=float(err);pidx=max(pidx,int(idx))
        max_error=max(max_error,err);total_error+=err
        hit_now,outside,_=exact_rectangle_grid_hit(blocked,geom,x,y,yaw,car['length_m'],car['width_m'])
        if trace:history.append(dict(step=k,time_s=k*dt,x_m=x,y_m=y,yaw_rad=yaw,
            cross_track_error_m=err,exact_collision=int(hit_now),oob=int(outside)))
        if hit_now:
            hit=True;oob|=outside;hit_step=k;why='collision_oob' if outside else 'collision_occupied';break
        if math.hypot(x-points[-1,0],y-points[-1,1])<=goal_tol:
            reached=True;why='reached';break
        if k==max_steps:break
        ti=pidx
        while ti<len(points)-1 and np.linalg.norm(points[ti]-[x,y])<look:ti+=1
        tx,ty=points[ti]
        alpha=_wrap(math.atan2(ty-y,tx-x)-yaw)
        desired=math.atan2(2*wheelbase*math.sin(alpha),look)
        delta=float(np.clip(desired,-maxsteer,maxsteer))
        sat+=int(abs(desired)>=maxsteer-1e-9);max_delta=max(max_delta,abs(delta))
        # Integrate kinematic model with constant speed, steering over dt.
        x+=speed*math.cos(yaw)*dt;y+=speed*math.sin(yaw)*dt
        yaw=_wrap(yaw+speed/wheelbase*math.tan(delta)*dt)
        steps+=1
    out.update(tracker_reached=int(reached),tracker_exact_collision=int(hit),tracker_oob=int(oob),
        tracker_max_error_m=max_error,tracker_mean_error_m=total_error/max(1,len(history) if trace else steps+1),
        tracker_duration_s=steps*dt,tracker_max_steer_deg=math.degrees(max_delta),tracker_steps=steps,
        tracker_steer_saturation_steps=sat,
        tracker_within_error_limit=int(max_error<=float(car['max_tracking_error_m'])),
        tracker_termination=why,tracker_collision_step=hit_step)
    return (out,history) if trace else out


def classify_outcome(planner_failed, start_hit, geometric, tracking):
    """Mutually exclusive ordered failure reason; keep all atomic flags separately."""
    if start_hit:return 'invalid_start_pose'
    if planner_failed:return 'planner_failure'
    if geometric['exact_waypoint_hit']:return 'static_waypoint_collision'
    if geometric['exact_swept_hit']:return 'static_interpolation_collision'
    if tracking['tracker_exact_collision']:return 'tracker_collision'
    if not tracking['tracker_reached']:return 'tracker_timeout_or_unreached'
    if not tracking['tracker_within_error_limit']:return 'tracking_error_limit'
    return 'vehicle_safe_success'
