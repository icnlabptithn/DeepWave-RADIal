#!/usr/bin/env python3
"""Measure actual on-device pipeline latency, not previously cached training timing.

Two scopes: CACHED excludes radar read/preprocessing/U-Net; END_TO_END uses a
trusted U-Net checkpoint + actual complex FFT and measures per stage.
Do NOT call a desktop/laptop an edge platform without specifying hardware.
"""
from __future__ import annotations
import argparse,time,json,sys,platform,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload,model_for
from radial_tiv.io import read_csv,atomic_csv,atomic_json,ensure_protocol,sha_file
from radial_tiv.benchmark import read_episodes,load_maps
from radial_tiv.geometry import project_occupancy
from radial_tiv.revision import geometry_from
from radial_tiv.r5_lattice import LatticeSettings,lattice_search
VERSION='r7_device_latency_1'

def profile(a):
    result={'os':platform.platform(),'cpu':platform.processor(),'python':sys.version,'cpu_count':os.cpu_count(),
            'target_hardware_claim':a.hardware_label,'benchmark_scope':'END_TO_END_UNET_TO_PLAN' if a.checkpoint else 'CACHED_PROBABILITY_TO_PLAN',
            'power_w_measured':None,'thermal_state_measured':None,'cold_start_included':False}
    try:
        import torch
        result.update(torch_version=torch.__version__,cuda_available=bool(torch.cuda.is_available()),device=a.device)
        if torch.cuda.is_available() and a.device.startswith('cuda'):
            result['cuda_device_name']=torch.cuda.get_device_name(torch.device(a.device))
    except ImportError:result['torch_version']='not installed'
    return result

def init_model(a,cfg):
    if not a.checkpoint:return None
    import torch
    ck=torch.load(a.checkpoint,map_location=a.device,weights_only=False)  # locally trusted only
    if 'model' not in ck or 'in_ch' not in ck:raise RuntimeError('Expected DeepWave checkpoint fields model/in_ch')
    if int(ck['in_ch'])!=32:raise RuntimeError('Expected 32-channel RADIal input')
    model=model_for(cfg,32,torch.device(a.device));model.load_state_dict(ck['model']);model.eval()
    def infer(arr):
        if arr.shape!=(512,256,32):raise ValueError('Unexpected radar feature shape: '+str(arr.shape))
        x=torch.from_numpy(np.ascontiguousarray(arr.transpose(2,0,1)[None])).to(a.device)
        with torch.inference_mode():
            p=torch.sigmoid(model(x))[0,0].detach().cpu().numpy().astype(np.float32)
        return 1-p
    return infer

def timing_stats(data):
    return {'n':len(data),'mean_ms':float(np.mean(data)),'median_ms':float(np.median(data)),
      'p95_ms':float(np.quantile(data,.95)),'p99_ms':float(np.quantile(data,.99)),
      'max_ms':float(max(data))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary-episodes',required=True);p.add_argument('--prediction-dir',required=True)
    p.add_argument('--out-root',required=True);p.add_argument('--r5-settings',default='configs/r5_vehicle.json');p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--checkpoint',help='Trusted original U-Net best.pt; enables true inference timing')
    p.add_argument('--data-root',help='RADIal raw source; required with --checkpoint')
    p.add_argument('--device',default='cpu');p.add_argument('--hardware-label',required=True,help='E.g. Jetson Orin NX 16GB / CPU desktop')
    p.add_argument('--cost',choices=('uniform','pred_occ'),default='pred_occ');p.add_argument('--heading-bins',choices=(32,64),type=int,default=32)
    p.add_argument('--warmup',type=int,default=3);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--limit',type=int,help='First N episodes, marked SUBSET not full')
    p.add_argument('--max-pred-diff',type=float,default=.01,help='Maximum absolute difference vs frozen same-seed cache for input parity')
    a=p.parse_args()
    if bool(a.checkpoint)!=bool(a.data_root):raise ValueError('--checkpoint and --data-root must be supplied together')
    if a.repeats<1 or a.warmup<0 or a.max_pred_diff<0:raise ValueError('Invalid timings/inference tolerance')
    eps=read_episodes(a.primary_episodes)
    if len(eps)!=300:raise RuntimeError('Requires frozen 300 episodes')
    if a.limit:
        if not 1<=a.limit<=300:raise ValueError('Invalid --limit')
        eps=eps[:a.limit]
    pred_dir=Path(a.prediction_dir)
    cfg=cfgload(a.config);settings=json.loads(Path(a.r5_settings).read_text());car=settings['car']
    cf=dict(settings['lattice']);cf['heading_bins']=a.heading_bins;conf=LatticeSettings(**cf)
    geom=geometry_from(cfg);source_hashes={e['frame_id']:sha_file(pred_dir/(e['frame_id']+'.npz')) for e in eps}
    pr={'version':VERSION,'config_sha':sha_file(a.config),'settings_sha':sha_file(a.r5_settings),
        'episode_sha':sha_file(a.primary_episodes),'prediction_protocol_sha':sha_file(pred_dir/'_protocol.json'),
        'prediction_hashes':source_hashes,'checkpoint_sha':sha_file(a.checkpoint) if a.checkpoint else None,
        'raw_data_root':str(Path(a.data_root).resolve()) if a.data_root else None,
        'repeats':a.repeats,'warmup':a.warmup,'cost':a.cost,'heading':a.heading_bins,
        'limit':a.limit,'device':a.device,'hardware_label':a.hardware_label,
        'max_pred_diff':a.max_pred_diff,'code_sha':sha_file(__file__)}
    out=Path(a.out_root);ensure_protocol(out,pr);meta=profile(a)
    infer=init_model(a,cfg)
    import torch
    def synchronize():
        if a.device.startswith('cuda'):torch.cuda.synchronize(torch.device(a.device))
    atomic_json(out/'R7_hardware_and_scope.json',meta)
    rows=[]
    for ei,e in enumerate(eps):
        part=out/'parts'/(e['episode_id']+'.csv')
        if part.exists():
            r=read_csv(part)
            if len(r)!=a.repeats:raise RuntimeError('Invalid cached latency result')
            rows+=r;continue
        observed=[]
        for j in range(a.warmup+a.repeats):
            times={};total_start=time.perf_counter_ns()
            if infer:
                path=Path(a.data_root)/'radar_FFT'/f"fft_{e['frame_id']}.npy"
                t0=time.perf_counter_ns();raw=np.load(path,allow_pickle=False)
                times['raw_io_ms']=(time.perf_counter_ns()-t0)/1e6
                if raw.shape!=(512,256,16) or not np.issubdtype(raw.dtype,np.complexfloating):
                    raise RuntimeError('Unexpected complex FFT dimensions/dtype '+str(raw.shape))
                t0=time.perf_counter_ns();features=np.concatenate((raw.real,raw.imag),axis=2).astype('float32')
                times['preprocess_ms']=(time.perf_counter_ns()-t0)/1e6
                synchronize();t0=time.perf_counter_ns();pp=infer(features);synchronize()
                times['inference_ms']=(time.perf_counter_ns()-t0)/1e6
                if j==0:
                    frozen,_,_=load_maps(pred_dir/(e['frame_id']+'.npz'))
                    difference=float(np.max(np.abs(pp-frozen)))
                    if difference>a.max_pred_diff:
                        raise RuntimeError(f'Current U-Net mismatch vs frozen seed cache: {difference} > {a.max_pred_diff}; check checkpoint/config')
                scope='END_TO_END_UNET_TO_PLAN'
            else:
                t0=time.perf_counter_ns();pp,_,_=load_maps(pred_dir/(e['frame_id']+'.npz'))
                times['cached_read_ms']=(time.perf_counter_ns()-t0)/1e6
                scope='CACHED_PROBABILITY_TO_PLAN'
            t0=time.perf_counter_ns();cart,_=project_occupancy(pp,geom,'bilinear','occupied')
            times['projection_ms']=(time.perf_counter_ns()-t0)/1e6
            start=(float(e['start_x_m']),float(e['start_y_m']),float(e.get('start_yaw_rad') or 0.))
            goal=(float(e['goal_x_m']),float(e['goal_y_m']))
            blocked=cart>=.5;risk=cart if a.cost=='pred_occ' else np.zeros_like(cart)
            t0=time.perf_counter_ns();path,met=lattice_search(blocked,risk,geom,start,goal,car,conf)
            times['planner_wall_ms']=(time.perf_counter_ns()-t0)/1e6
            times['total_wall_ms']=(time.perf_counter_ns()-total_start)/1e6
            if j>=a.warmup:
                observed.append(dict(episode_id=e['episode_id'],frame_id=e['frame_id'],sequence_id=e['sequence_id'],
                    repeat=j-a.warmup,scope=scope,returned=int(path is not None),search_reason=met['reason'],
                    search_expansions=met['expansions'],**times))
        atomic_csv(part,observed);rows+=observed
        if (ei+1)%30==0:print('R7 latency',ei+1,'/',len(eps),flush=True)
    atomic_csv(out/'R7_device_latency_samples.csv',rows)
    summary=[]
    for field in ('raw_io_ms','preprocess_ms','inference_ms','cached_read_ms','projection_ms','planner_wall_ms','total_wall_ms'):
        values=[float(r[field]) for r in rows if field in r and r[field] not in ('',None)]
        if values:summary.append(dict(metric=field,**timing_stats(values)))
    atomic_csv(out/'R7_device_latency_summary.csv',summary)
    atomic_json(out/'checkpoint_R7_04.json',{'status':'PASS','n_episodes':len(eps),'samples':len(rows),
       'scope':meta['benchmark_scope'],'warning':'No measured power draw, thermal stability, deadline misses or real-time scheduler guarantee'})
    print('Latency',meta['benchmark_scope'],len(rows),'measurements on',a.hardware_label)
if __name__=='__main__':main()
