"""Idempotent per-frame test predictions and timing measurements."""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import torch
from .data import Prepared,validate_splits
from .io import atomic_npz,atomic_csv,ensure_protocol,sha_file
from .training import build,load_ckpt


def export_predictions(cfg,prepared,split_dir,ckpt_path,out,device=None):
    split=validate_splits(split_dir,Path(prepared)/'prepared_manifest.csv')
    ckpt_path=Path(ckpt_path);out=Path(out)
    ck=load_ckpt(ckpt_path,'cpu')
    if ck.get('architecture')!=cfg['model'] or ck.get('data_config')!=cfg['data']:
        raise RuntimeError('Checkpoint model/data configuration mismatch; do not use wrong preprocessing')
    ensure_protocol(out,{'checkpoint_sha256':sha_file(ckpt_path),
                          'test_split_sha256':sha_file(Path(split_dir)/'test.txt'),
                          'model_signature':ck['signature'],
                          'label_semantics':'1=occupied,0=free','polar_grid':(cfg['data']['height'],cfg['data']['width'])})
    d=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model=build(cfg,d);model.load_state_dict(ck['model']);model.eval()
    ds=Prepared(prepared,split['test'],cfg);timing=[]
    for idx in range(len(ds)):
        fid=ds.ids[idx];path=out/f'{fid}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                if data['p_occ'].shape!=(256,224) or data['gt_occ'].shape!=(256,224):raise ValueError(f'Corrupt/stale prediction {fid}')
            continue
        x,y,_=ds[idx]
        with torch.inference_mode():
            if d.type=='cuda':torch.cuda.synchronize()
            ts=time.perf_counter();logits=model(torch.from_numpy(x[None]).to(d))
            if d.type=='cuda':torch.cuda.synchronize()
            ms=(time.perf_counter()-ts)*1000
            p=torch.sigmoid(logits).cpu().numpy()[0,0].astype(np.float32)
        if p.shape!=y.shape:raise ValueError('Logits map shape mismatch')
        extra={'p_occ':p,'gt_occ':y,'inference_ms':np.float32(ms)}
        with np.load(Path(prepared)/'radar'/f'{fid}.npz',allow_pickle=False) as raw:
            if 'speed_mps' in raw:extra['speed_mps']=np.asarray(raw['speed_mps'],dtype=np.float32)
        atomic_npz(path,**extra)
        timing.append({'frame_id':fid,'inference_ms':ms,'device':str(d)})
        if (idx+1)%50==0:print('Exported',idx+1,'/',len(ds),flush=True)
    # Recover complete per-frame timing from each atomic prediction file on rerun.
    timing=[]
    for fid in ds.ids:
        with np.load(out/f'{fid}.npz',allow_pickle=False) as z:
            timing.append({'frame_id':fid,'inference_ms':float(z['inference_ms']) if 'inference_ms' in z.files else '',
                           'device':str(d)})
    atomic_csv(out/'inference_timing_per_frame.csv',timing,fields=['frame_id','inference_ms','device'])
    print('Predictions ready',len(ds),'frames in',out)
    return out
