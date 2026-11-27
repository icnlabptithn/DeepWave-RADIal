"""Held-out probability calibration, boundary and radial error diagnostics.

The p_occ field is a *segmentation score*, not a measured collision probability.
This module evaluates whether it is calibrated for binary pixel occupancy labels.
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import binary_dilation,binary_erosion
from .benchmark import load_maps
from .geometry import project_occupancy
from .revision import geometry_from
from .io import atomic_csv,atomic_json,read_csv,sha_file,ensure_protocol


def reliability(p,gt,n_bins=15):
    p=np.asarray(p,dtype=float).ravel();gt=np.asarray(gt,dtype=float).ravel()
    if p.size!=gt.size or p.size==0:raise ValueError('Invalid calibration inputs')
    if np.any((p<0)|(p>1)) or np.any((gt<0)|(gt>1)) or not np.isfinite(p).all():
        raise ValueError('Occupancy scores/targets must be in [0,1]')
    y=gt>=.5
    bins=np.minimum((p*n_bins).astype(int),n_bins-1)
    count=np.bincount(bins,minlength=n_bins).astype(int)
    sums=np.bincount(bins,weights=p,minlength=n_bins)
    observed=np.bincount(bins,weights=y.astype(float),minlength=n_bins)
    return count,sums,observed,float(np.sum((p-y)**2)),int(p.size)


def error_counts(p,gt,mask,thr=.5):
    pred=np.asarray(p)>=thr;true=np.asarray(gt)>=.5;m=np.asarray(mask,dtype=bool)
    return {'tp':int(np.sum(pred&true&m)),'tn':int(np.sum(~pred&~true&m)),
            'fp':int(np.sum(pred&~true&m)),'fn':int(np.sum(~pred&true&m)),
            'n':int(np.sum(m))}


def evaluate_map_diagnostics(cfg,predictions,index_csv,out,bin_count=15,boundary_m=.6):
    """Restartable, auditable calibration; NOT collision-probability calibration."""
    out=Path(out);predictions=Path(predictions)
    provenance=predictions/'_protocol.json'
    if not provenance.exists():raise FileNotFoundError('Missing predictions/_protocol.json')
    frame_paths=sorted(predictions.glob('*.npz'))
    if not frame_paths:raise ValueError('No predicted frames')
    if index_csv and Path(index_csv).exists():
        info={f'{int(r["sample_id"]):06d}':r for r in read_csv(index_csv)}
    else:info={}
    proto={'calibration_bins':bin_count,'boundary_m':boundary_m,
           'preprocess_provenance_sha':sha_file(provenance),
           'sample_index_sha':sha_file(index_csv) if index_csv and Path(index_csv).exists() else None,
           'frame_ids':[p.stem for p in frame_paths],
           'calibration_code_sha256':sha_file(Path(__file__)),
           'geometry_code_sha256':sha_file(Path(__file__).parent/'geometry.py')}
    ensure_protocol(out,proto)
    parts=out/'parts';parts.mkdir(exist_ok=True)
    g=geometry_from(cfg);x,y=g.coords();r=np.hypot(x,y)
    ranges=[(0.,15.),(15.,30.),(30.,50.),(50.,g.r_max)]
    for k,path in enumerate(frame_paths):
        part=parts/(path.stem+'.json')
        if part.exists():
            old=json.loads(part.read_text(encoding='utf-8'))
            if old.get('version')!=1 or old.get('frame_id')!=path.stem:raise RuntimeError(f'Corrupted part: {part}')
            continue
        p,gt,_=load_maps(path)
        n,sums,obs,brier,N=reliability(p,gt,bin_count)
        pc,seen=project_occupancy(p,g,'bilinear','occupied')
        gc,_=project_occupancy(gt,g,'bilinear','occupied')
        truth=gc>=.5
        width=max(1,int(np.ceil(boundary_m/g.resolution)))
        boundary=binary_dilation(truth,iterations=width)^binary_erosion(truth,iterations=width)
        record={'version':1,'frame_id':path.stem,
            'sequence_id':info.get(path.stem,{}).get('sequence_id',''),
            'difficulty':info.get(path.stem,{}).get('difficulty',''),
            'bin_counts':n.tolist(),'bin_sum_p':sums.tolist(),'bin_sum_y':obs.tolist(),
            'brier_sum':brier,'n_pixels':N,
            'calibration_ece_frame':float(np.sum(np.abs((sums/np.maximum(n,1))-
                                        (obs/np.maximum(n,1)))*n)/max(1,N)),
            'boundary':error_counts(pc,gc,seen&boundary),
            'nonboundary':error_counts(pc,gc,seen&~boundary),
            'distance':{f'{lo:g}_{hi:g}m':error_counts(pc,gc,seen&(r>=lo)&(r<hi)) for lo,hi in ranges}}
        atomic_json(part,record)
        if k%100==0:print('CALIBRATION',k+1,'/',len(frame_paths),flush=True)
    records=[json.loads((parts/(p.stem+'.json')).read_text(encoding='utf-8')) for p in frame_paths]
    C=np.asarray([a['bin_counts'] for a in records],dtype=np.int64).sum(axis=0)
    P=np.asarray([a['bin_sum_p'] for a in records]).sum(axis=0)
    Y=np.asarray([a['bin_sum_y'] for a in records]).sum(axis=0)
    n_total=int(C.sum())
    bins=[{'bin':k,'p_left':k/bin_count,'p_right':(k+1)/bin_count,
           'count':int(C[k]),'mean_predicted_occ':float(P[k]/C[k]) if C[k] else None,
           'empirical_occ_fraction':float(Y[k]/C[k]) if C[k] else None} for k in range(bin_count)]
    atomic_csv(out/'reliability_bins.csv',bins)
    def rows_for(group,key):
        groups={}
        for rr in records:
            name=rr[group] if isinstance(rr[group],str) else str(rr[group])
            if name not in groups:groups[name]=[]
            groups[name].append(rr)
        return [{'group':key,'value':name,'n_frames':len(vals),
                'mean_ece':float(np.mean([v['calibration_ece_frame'] for v in vals])),
                'brier_score':sum(v['brier_sum'] for v in vals)/max(1,sum(v['n_pixels'] for v in vals))}
                for name,vals in sorted(groups.items())]
    atomic_csv(out/'calibration_by_sequence.csv',rows_for('sequence_id','sequence_id'))
    atomic_csv(out/'calibration_by_difficulty.csv',rows_for('difficulty','difficulty'))
    dist=[]
    from .map_metrics import _rates
    for category in ('boundary','nonboundary'):
        accum={k:sum(rec[category][k] for rec in records) for k in ('tp','tn','fp','fn','n')}
        dist.append({'region':category,'n_frames':len(records),**accum,**_rates(accum)})
    for key in records[0]['distance']:
        accum={k:sum(rec['distance'][key][k] for rec in records) for k in ('tp','tn','fp','fn','n')}
        dist.append({'region':'range_'+key,'n_frames':len(records),**accum,**_rates(accum)})
    atomic_csv(out/'boundary_and_distance_errors.csv',dist)
    ece=float(np.sum(np.abs(P/C.clip(min=1)-Y/C.clip(min=1))*C)/max(1,n_total))
    summary={'frame_count':len(records),'n_pixels':n_total,'ece_15bins':ece,
      'mean_frame_ece':float(np.mean([a['calibration_ece_frame'] for a in records])),
      'brier_score':sum(a['brier_sum'] for a in records)/max(1,n_total),
      'n_sequences':len(set(r['sequence_id'] for r in records if r['sequence_id'])),
      'limitations':'Calibration relative to pixel occupancy labels only; does NOT estimate vehicle collision probability.'}
    atomic_csv(out/'calibration_summary.csv',[summary]);atomic_json(out/'report.json',summary)
    return summary
