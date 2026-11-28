#!/usr/bin/env python3
"""Pose-registered, time-indexed SHADOW replanning (NOT closed-loop driving).

Requires *measured* timestamps and global pose of radar and vehicle at each
frame. The stale comparator warps the preceding predicted map into the current
radar coordinate frame. No identity registration or fabricated timestamps.
Compare fresh/stale with the same vehicle pose, target, GT, lattice and cost.
"""
from __future__ import annotations
import argparse,math,json,sys,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload
from radial_tiv.io import read_csv,atomic_csv,atomic_json,ensure_protocol,sha_file
from radial_tiv.benchmark import load_maps
from radial_tiv.geometry import project_occupancy
from radial_tiv.revision import geometry_from
from radial_tiv.r5_lattice import lattice_search,LatticeSettings,audit_poses,track_poses
VERSION='r7_registered_temporal_1'
FIELDS=('frame_id','sequence_id','timestamp_s','radar_x_world_m','radar_y_world_m','radar_yaw_world_rad',
 'vehicle_x_world_m','vehicle_y_world_m','vehicle_yaw_world_rad','goal_x_world_m','goal_y_world_m')

def transform_world_to_local(x,y,tx,ty,yaw):
    c,s=math.cos(yaw),math.sin(yaw);dx=x-tx;dy=y-ty
    return c*dx+s*dy,-s*dx+c*dy

def transform_local_to_world(x,y,tx,ty,yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return tx+c*x-s*y,ty+s*x+c*y

def load_registration(path,min_rows=2):
    src=read_csv(path)
    if not src:raise ValueError('No measured trajectory rows')
    if not set(FIELDS).issubset(src[0]):raise ValueError('Registration missing: '+str(set(FIELDS)-set(src[0])))
    seq=defaultdict(list);ids=set()
    for r in src:
        if (r['frame_id'],r['sequence_id']) in ids:raise ValueError('Repeated frame/sequence')
        ids.add((r['frame_id'],r['sequence_id']))
        if not r['frame_id'].isdigit() or len(r['frame_id'])!=6:raise ValueError('Use six-digit RADIal frame identifiers')
        for k in FIELDS[2:]:
            r[k]=float(r[k]);
            if not math.isfinite(r[k]):raise ValueError('Nonfinite measured pose/time '+str(r['frame_id']))
        if r['timestamp_s']<0:raise ValueError('Invalid timestamp')
        seq[r['sequence_id']].append(r)
    if not all(len(v)>=min_rows for v in seq.values()):raise ValueError('Each sequence needs >=2 synchronized observations')
    for sid,rows in seq.items():
        rows.sort(key=lambda x:x['timestamp_s'])
        if any(y['timestamp_s']<=x['timestamp_s'] for x,y in zip(rows,rows[1:])):
            raise ValueError('Duplicate/nonmonotonic time '+sid)
        if max(abs(y['goal_x_world_m']-rows[0]['goal_x_world_m'])+abs(y['goal_y_world_m']-rows[0]['goal_y_world_m']) for y in rows)>1e-6:
            raise ValueError('Fixed global target changes within sequence: '+sid)
    return seq

def warp_previous_map(prev_map,prev_pose,current_pose,geom):
    # Each CURRENT cell centre is transformed to WORLD, then PREVIOUS radar.
    cx,cy=geom.coords()
    cp,sp=np.cos(current_pose[2]),np.sin(current_pose[2])
    wx=current_pose[0]+cp*cx-sp*cy;wy=current_pose[1]+sp*cx+cp*cy
    pp,ss=np.cos(prev_pose[2]),np.sin(prev_pose[2])
    dx=wx-prev_pose[0];dy=wy-prev_pose[1]
    px=pp*dx+ss*dy;py=-ss*dx+pp*dy
    col=(px-geom.x_min)/geom.resolution-.5;row=(py-geom.y_min)/geom.resolution-.5
    tol=1e-7  # floating-point error at unchanged cell centres
    valid=(row>=-tol)&(row<=prev_map.shape[0]-1+tol)&(col>=-tol)&(col<=prev_map.shape[1]-1+tol)
    rr=np.clip(row,0,prev_map.shape[0]-1);cc=np.clip(col,0,prev_map.shape[1]-1)
    occ=map_coordinates(prev_map,[rr,cc],order=1,mode='nearest',prefilter=False)
    return np.where(valid,occ,1.).astype(np.float32),float(np.mean(valid))

def run_arm(occ,gt_cart,geom,start,goal,car,conf,cost):
    blocked=occ>=.5;risk=occ if cost=='pred_occ' else np.zeros_like(occ)
    path,met=lattice_search(blocked,risk,geom,start,goal,car,conf)
    aud=audit_poses(path,gt_cart>=.5,geom,car)
    tr,_=track_poses(path,gt_cart>=.5,geom,car,float(car['tracking_speed_mps']))
    success=int(bool(path) and not aud['footprint_label_hit'] and not tr['tracker_collision'] and tr['tracker_reached'] and tr['tracker_within_error'])
    return {'returned':int(path is not None),'search_reason':met['reason'],'search_ms':met['search_ms'],
            'path_length_m':met['distance_m'] if path else '',
            'sampled_footprint_hit':aud['footprint_label_hit'] if path else '',
            'tracker_collision':tr['tracker_collision'],'vehicle_safe_success':success}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration-csv',required=True,help='External measured timestamps, radar and vehicle world poses, fixed goals')
    p.add_argument('--prediction-dir',required=True,help='One seed_XXXX/predictions directory')
    p.add_argument('--config',default='configs/paper.yaml');p.add_argument('--r5-settings',default='configs/r5_vehicle.json')
    p.add_argument('--out-root',required=True);p.add_argument('--heading-bins',choices=(32,64),type=int,default=32)
    p.add_argument('--cost',choices=('uniform','pred_occ'),default='pred_occ')
    p.add_argument('--max-gap-s',type=float,required=True,help='Maximum measured interframe gap for stale comparison')
    p.add_argument('--min-warp-coverage',type=float,default=.75)
    a=p.parse_args();seq=load_registration(a.registration_csv)
    if a.max_gap_s<=0 or not .5<=a.min_warp_coverage<=1:raise ValueError('Invalid gap/coverage')
    root=Path(a.prediction_dir);settings=json.loads(Path(a.r5_settings).read_text());car=settings['car']
    cf=dict(settings['lattice']);cf['heading_bins']=a.heading_bins;conf=LatticeSettings(**cf)
    geom=geometry_from(cfgload(a.config));src={r['frame_id'] for rows in seq.values() for r in rows}
    for fid in src:
        if not (root/(fid+'.npz')).is_file():raise FileNotFoundError(root/(fid+'.npz'))
    protocol={'version':VERSION,'registration_sha':sha_file(a.registration_csv),'prediction_protocol_sha':sha_file(root/'_protocol.json'),
          'r5_sha':sha_file(a.r5_settings),'config_sha':sha_file(a.config),
          'prediction_file_sha':{fid:sha_file(root/(fid+'.npz')) for fid in src},'max_gap_s':a.max_gap_s,
          'min_warp_coverage':a.min_warp_coverage,'heading_bins':a.heading_bins,'cost':a.cost,'code_sha':sha_file(__file__)}
    out=Path(a.out_root);ensure_protocol(out,protocol);rows=[]
    for sid,segment in sorted(seq.items()):
        previous=None;previous_pose=None;previous_time=None
        for k,r in enumerate(segment):
            pth=out/'parts'/hashlib.sha256(sid.encode()).hexdigest()[:16]/(r['frame_id']+'.csv')
            if pth.is_file():
                cached=read_csv(pth)
                if not cached or not any(t['mode']=='fresh' for t in cached):raise RuntimeError('Invalid temporal part')
                rows.extend(cached)
            radarpose=tuple(r[x] for x in ('radar_x_world_m','radar_y_world_m','radar_yaw_world_rad'))
            startxy=transform_world_to_local(r['vehicle_x_world_m'],r['vehicle_y_world_m'],*radarpose)
            goal=transform_world_to_local(r['goal_x_world_m'],r['goal_y_world_m'],*radarpose)
            start=(*startxy,((r['vehicle_yaw_world_rad']-radarpose[2]+math.pi)%(2*math.pi)-math.pi))
            pp,gt,_=load_maps(root/(r['frame_id']+'.npz'))
            with np.load(root/(r['frame_id']+'.npz'),allow_pickle=False) as z:
                if 'sequence_id' not in z.files or str(z['sequence_id'].item())!=sid:raise RuntimeError('Sequence ID mismatch '+r['frame_id'])
            fresh,_=project_occupancy(pp,geom,'bilinear','occupied')
            gtmap,_=project_occupancy(gt,geom,'bilinear','occupied')
            arms=[('fresh',fresh,1.)]
            dt=r['timestamp_s']-previous_time if previous_time is not None else None
            if previous is not None and dt is not None and dt<=a.max_gap_s:
                stale,overlap=warp_previous_map(previous,previous_pose,radarpose,geom)
                if overlap>=a.min_warp_coverage:arms.append(('previous_warped',stale,overlap))
            if not pth.is_file():
                local=[]
                for mode,map_occ,coverage in arms:
                    o=run_arm(map_occ,gtmap,geom,start,goal,car,conf,a.cost)
                    local.append(dict(sequence_id=sid,frame_id=r['frame_id'],timestamp_s=r['timestamp_s'],
                       mode=mode,dt_s=dt if dt is not None else '',warp_coverage=coverage,
                       start_local_x_m=start[0],start_local_y_m=start[1],goal_local_x_m=goal[0],goal_local_y_m=goal[1],**o))
                atomic_csv(pth,local);rows.extend(local)
            previous=fresh;previous_pose=radarpose;previous_time=r['timestamp_s']
    # Exact same-frame comparisons, excluding unmatched first frame/gaps.
    atomic_csv(out/'R7_temporal_per_frame.csv',rows)
    by=defaultdict(dict)
    for r in rows:
        if r['mode'] in by[(r['sequence_id'],r['frame_id'])]:raise RuntimeError('Duplicate temporal arm')
        by[(r['sequence_id'],r['frame_id'])][r['mode']]=r
    paired=[]
    for (sid,fid),arms in by.items():
        if len(arms)!=2:continue
        a,b=arms['fresh'],arms['previous_warped']
        paired.append(dict(sequence_id=sid,frame_id=fid,dt_s=a['dt_s'],warp_coverage=b['warp_coverage'],
            fresh_returned=a['returned'],stale_returned=b['returned'],
            fresh_vehicle_safe_success=a['vehicle_safe_success'],stale_vehicle_safe_success=b['vehicle_safe_success'],
            fresh_search_ms=a['search_ms'],stale_search_ms=b['search_ms']))
    atomic_csv(out/'R7_temporal_paired_frames.csv',paired)
    atomic_json(out/'checkpoint_R7_03.json',{'status':'PASS' if paired else 'NO_MATCHED_TEMPORAL_PAIRS',
          'n_observations':len(src),'n_sequences':len(seq),'matched_pairs':len(paired),
          'scope':'registered offline shadow replanning; no actuation, no dynamic avoidance certificate'})
    print('Registered temporal frames',len(src),'matched current-vs-warped-previous',len(paired))
if __name__=='__main__':main()
