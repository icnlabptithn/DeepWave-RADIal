"""R5: finite-footprint, forward-only kinematic motion-primitive A*.

The search is over quantized (x,y,yaw) keys, but retains continuous poses.
It is a Hybrid-A*-like DIAGNOSTIC, not the original 4-connected A*, and
quantized state merging does not guarantee continuous-space optimality.
Static map collision: exact rectangle-vs-closed-square SAT at samples along
primitives. Between sampled poses no continuous-time certificate is claimed.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq, math, time
import numpy as np
from .r4_vehicle import exact_rectangle_grid_hit

VERSION='r5_vehicle_lattice_0.2'

@dataclass(frozen=True)
class LatticeSettings:
    primitive_length_m:float=.6
    collision_step_m:float=.1
    xy_bin_m:float=.4
    heading_bins:int=32
    max_expansions:int=6000
    goal_tolerance_m:float=.8
    steer_penalty:float=.02
    allow_reverse:bool=False
    def __post_init__(self):
        if self.allow_reverse:raise ValueError('R5 implements forward-only motion')
        if not (0<self.collision_step_m<=self.primitive_length_m and
                0<self.xy_bin_m and self.heading_bins>=8 and self.max_expansions>0 and
                0<self.goal_tolerance_m and self.steer_penalty>=0):
            raise ValueError('Invalid lattice settings')


def wrap(a):return (a+math.pi)%(2*math.pi)-math.pi

class FootprintMap:
    """Fast rejection of empty axis-aligned bounding boxes; SAT otherwise."""
    def __init__(self, blocked,geom,length,width):
        self.blocked=np.asarray(blocked,bool);self.geom=geom
        self.length=float(length);self.width=float(width)
        v=self.blocked.astype(np.int64)
        self.integral=np.pad(v,((1,0),(1,0))).cumsum(0).cumsum(1)
    def hit(self,x,y,yaw):
        c,s=math.cos(yaw),math.sin(yaw)
        hx=(abs(c)*self.length+abs(s)*self.width)*.5
        hy=(abs(s)*self.length+abs(c)*self.width)*.5
        g=self.geom;eps=1e-9
        if x-hx<g.x_min-eps or x+hx>g.x_max+eps or y-hy<g.y_min-eps or y+hy>g.y_max+eps:
            return True
        r0=max(0,int(math.floor((y-hy-g.y_min)/g.resolution)))
        r1=min(self.blocked.shape[0],int(math.floor((y+hy-g.y_min)/g.resolution))+1)
        c0=max(0,int(math.floor((x-hx-g.x_min)/g.resolution)))
        c1=min(self.blocked.shape[1],int(math.floor((x+hx-g.x_min)/g.resolution))+1)
        I=self.integral
        if I[r1,c1]-I[r0,c1]-I[r1,c0]+I[r0,c0]==0:return False
        return exact_rectangle_grid_hit(self.blocked,g,x,y,yaw,self.length,self.width)[0]


def integrate(pose,steer,length_m,wheelbase,steps):
    """Deterministic midpoint bicycle integration, pose centred on vehicle."""
    x,y,yaw=map(float,pose)
    ds=length_m/steps;k=math.tan(steer)/wheelbase
    trajectory=[]
    for _ in range(steps):
        mid=yaw+.5*ds*k
        x+=ds*math.cos(mid);y+=ds*math.sin(mid)
        yaw=wrap(yaw+ds*k)
        trajectory.append((x,y,yaw))
    return trajectory


def lattice_search(blocked,risk,geom,start,goal,car,conf:LatticeSettings,lambda_risk=1.,car_margin_m=0.):
    """Returns (path: list of continuous poses or None, metrics)."""
    tic=time.perf_counter(); blocked=np.asarray(blocked,bool);risk=np.asarray(risk,float)
    if blocked.shape!=risk.shape or not np.all(np.isfinite(risk)) or (risk<0).any() or lambda_risk<0:
        raise ValueError('Incompatible nonnegative finite risk/occupancy')
    length=car['length_m']+2*car_margin_m;width=car['width_m']+2*car_margin_m
    hit=FootprintMap(blocked,geom,length,width)
    x,y,yaw=map(float,start);gx,gy=map(float,goal)
    def reply(path,reason,expansions,generated):
        return path,dict(reason=reason,expansions=expansions,generated=generated,
            search_ms=1000*(time.perf_counter()-tic),n_path_poses=len(path or []),
            distance_m=path_length(path),turning_min_radius_m=car['wheelbase_m']/math.tan(math.radians(car['max_steer_deg'])))
    if hit.hit(x,y,yaw):return reply(None,'predicted_invalid_start',0,0)
    # Orientation at goal is deliberately NOT prescribed (the data lack a measured goal yaw).
    if not (geom.x_min<=gx<geom.x_max and geom.y_min<=gy<geom.y_max):
        return reply(None,'goal_outside_grid',0,0)
    if math.hypot(x-gx,y-gy)<=conf.goal_tolerance_m:
        return reply([(x,y,yaw)],'success',0,0)
    maxsteer=math.radians(float(car['max_steer_deg']))
    wheelbase=float(car['wheelbase_m'])
    if min(wheelbase,length,width)<=0:raise ValueError('Invalid car dimensions')
    steerings=(-maxsteer,0.,maxsteer)
    nsteps=int(math.ceil(conf.primitive_length_m/conf.collision_step_m))
    def key(p):
        # round x/y relative to map origin (deterministic quantization)
        return (int(round((p[0]-geom.x_min)/conf.xy_bin_m)),
                int(round((p[1]-geom.y_min)/conf.xy_bin_m)),
                int(round((wrap(p[2])+math.pi)/(2*math.pi)*conf.heading_bins))%conf.heading_bins)
    def heuristic(p):return max(0.,math.hypot(p[0]-gx,p[1]-gy)-conf.goal_tolerance_m)
    poses=[(x,y,yaw)];parents=[-1];segments=[[]];gcost=[0.];best={key(poses[0]):0.}
    heap=[(heuristic(poses[0]),0,0)];counter=0;expansions=0;generated=0
    while heap and expansions<conf.max_expansions:
        _,_,node=heapq.heappop(heap)
        pose=poses[node];k=key(pose)
        if abs(gcost[node]-best.get(k,float('inf')))>1e-9:continue
        expansions+=1
        if math.hypot(pose[0]-gx,pose[1]-gy)<=conf.goal_tolerance_m:
            chunks=[];j=node
            while j>=0:
                chunks.append(segments[j]);j=parents[j]
            route=[poses[0]]
            for seg in reversed(chunks):route.extend(seg)
            return reply(route,'success',expansions,generated)
        for delta in steerings:
            seg=integrate(pose,delta,conf.primitive_length_m,wheelbase,nsteps)
            if any(hit.hit(*q) for q in seg):continue
            endpoint=seg[-1];kk=key(endpoint)
            # Cost is nonnegative. Risk is sampled along the primitive.
            accum=0.
            for xx,yy,_ in seg:
                rr,cc=geom.to_cell(xx,yy)
                accum+=max(0.,float(risk[rr,cc]))/len(seg)
            motioncost=conf.primitive_length_m*(1.+lambda_risk*accum+
                         conf.steer_penalty*abs(delta)/maxsteer)
            newcost=gcost[node]+motioncost
            if newcost>=best.get(kk,float('inf'))-1e-10:continue
            best[kk]=newcost
            poses.append(endpoint);parents.append(node);segments.append(seg);gcost.append(newcost)
            generated+=1;counter+=1
            heapq.heappush(heap,(newcost+heuristic(endpoint),counter,len(poses)-1))
    return reply(None,'expansion_cap' if heap else 'search_exhausted',expansions,generated)


def path_length(path):
    if not path or len(path)<2:return 0.
    return sum(math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(path[:-1],path[1:]))


def audit_poses(poses,gt_blocked,geom,car,margin_m=0.):
    if not poses:return dict(footprint_label_hit=None,first_collision_step=None,pose_count=0)
    checker=FootprintMap(gt_blocked,geom,car['length_m']+2*margin_m,car['width_m']+2*margin_m)
    first=next((j for j,p in enumerate(poses) if checker.hit(*p)),None)
    return dict(footprint_label_hit=int(first is not None),first_collision_step=first,pose_count=len(poses))


def track_poses(path,gt_blocked,geom,car,speed_mps=3.,trace=False):
    """Follow continuous reference poses; SAT-test each tracking integration step.

    Offline kinematic bicycle/pure pursuit. Excludes actuation delay, tyre slip,
    moving obstacles and real braking; NOT a proof of road safety.
    """
    if not path:return ({'tracker_reached':0,'tracker_collision':0,'tracker_max_error_m':None,
                         'tracker_termination':'no_path','tracker_steps':0,'tracker_steer_saturation_steps':0,
                         'tracker_within_error':0},[])
    if speed_mps<=0:raise ValueError('Speed must be positive')
    pts=np.asarray(path,float)
    checker=FootprintMap(gt_blocked,geom,car['length_m'],car['width_m'])
    dt=min(float(car['dt_s']),geom.resolution/(2*speed_mps))
    max_steps=min(50000,int(math.ceil(float(car['max_duration_s'])/dt)))
    x,y,yaw=map(float,path[0]);maxerr=0.;sumerr=0.;sat=0;trail=[];reached=False;collision=False
    why='max_duration';steps=0;forward_idx=0
    maxsteer=math.radians(float(car['max_steer_deg']))
    look=float(car['lookahead_m']);wheel=float(car['wheelbase_m'])
    goal=np.asarray(pts[-1,:2]);
    for k in range(max_steps+1):
        # local nearest segment/point among monotone forward window
        window=pts[forward_idx:min(len(pts),forward_idx+100),:2]
        jj=int(np.argmin(np.sum((window-[x,y])**2,axis=1)));forward_idx+=jj
        err=float(np.linalg.norm(pts[forward_idx,:2]-[x,y]));maxerr=max(maxerr,err);sumerr+=err
        hit=checker.hit(x,y,yaw)
        if trace:trail.append(dict(step=k,time_s=k*dt,x_m=x,y_m=y,yaw_rad=yaw,error_m=err,
                                   gt_footprint_collision=int(hit)))
        if hit:collision=True;why='gt_footprint_hit';break
        if np.linalg.norm(goal-[x,y])<=car['goal_tolerance_m']:
            reached=True;why='reached';break
        if k==max_steps:break
        idx=forward_idx
        while idx<len(pts)-1 and np.linalg.norm(pts[idx,:2]-[x,y])<look:idx+=1
        tx,ty=pts[idx,:2];a=wrap(math.atan2(ty-y,tx-x)-yaw)
        desired=math.atan2(2*wheel*math.sin(a),look)
        steer=float(np.clip(desired,-maxsteer,maxsteer))
        sat+=int(abs(desired)>=maxsteer-1e-9)
        # bicycle midpoint integration
        ds=speed_mps*dt;curv=math.tan(steer)/wheel
        x+=ds*math.cos(yaw+.5*ds*curv);y+=ds*math.sin(yaw+.5*ds*curv)
        yaw=wrap(yaw+ds*curv);steps+=1
    metrics=dict(tracker_reached=int(reached),tracker_collision=int(collision),
                 tracker_max_error_m=maxerr,tracker_mean_error_m=sumerr/max(1,steps+1),
                 tracker_within_error=int(maxerr<=car['max_tracking_error_m']),
                 tracker_termination=why,tracker_steps=steps,
                 tracker_steer_saturation_steps=sat,tracker_time_s=steps*dt)
    return metrics,trail
