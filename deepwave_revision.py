"""Paper-aligned, restartable RADIal experiments built on the original DeepWave loader and UNetSmall.

Inputs: Valeo RADIal ready-to-use dataset (not raw ADC) and explicitly configured protocol.
No pre-trained weights, original 300 episodes or unreported vehicle speeds are invented.
"""
from __future__ import annotations
import argparse
import csv
import json
from contextlib import contextmanager
import os
import platform
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady, radial_collate
from radial_edge_nav.src.data.splits import SEQUENCES
from radial_edge_nav.src.models.unet_small import UNetSmall
from radial_edge_nav.src.utils.metrics import compute_metrics_free_occ
from radial_tiv.io import (atomic_csv, atomic_json, atomic_npz, atomic_torch,
                            read_csv, sha_file, sha_data, ensure_protocol)


def cfgload(path):
    cfg=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    g=cfg['geometry']; p=cfg['planner']; d=cfg['deepwave'];tr=cfg['train']
    expected={'r_max':103.,'theta_total_deg':89.6,'x_min':0.,'x_max':40.,
              'y_min':-20.,'y_max':20.,'resolution':.2}
    for k,v in expected.items():
        if float(g[k])!=v:raise ValueError(f'Paper geometry {k} must be {v}, got {g[k]}')
    if (p['projection']!='bilinear' or int(p['connectivity'])!=4 or
        float(p['threshold'])!=.5 or float(p['lambda_risk'])!=1. or
        int(p['density_window'])!=5 or float(p['out_of_fov_occ'])!=1.):
        raise ValueError('Base manuscript configuration changed. Change ablations, not core planner.')
    if d['loss']!='bce' or d['optimizer']!='Adam':raise ValueError('Article run requires BCE and Adam')
    if int(tr['near_rows'])!=124:raise ValueError('Paper near range is 124 polar rows')
    if int(cfg['model']['base_channels'])<1:raise ValueError('base_channels invalid')
    return cfg


def seed_everything(seed,deterministic=True):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True,warn_only=False)


def get_rng():
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'cpu':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def put_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda'])


def dataset_index(ds):
    records=[]
    for sid in sorted(ds.sample_ids):
        rowidx=ds.label_dict[int(sid)][0]
        seq=str(ds.labels[rowidx,14])
        if not seq or seq.lower()=='nan':raise ValueError(f'Sample {sid} sequence missing')
        diff=int(ds.labels[rowidx,-1])
        if seq in SEQUENCES['Validation']: split='val'
        elif seq in SEQUENCES['Test']:split='test'
        else:split='train'
        records.append({'frame_id':f'{int(sid):06d}','sample_id':int(sid),
                        'sequence_id':seq,'difficulty':diff,'split':split})
    return records


def index_dataset(data_root,folder,cfg,check_n=2):
    root=Path(data_root).resolve();dest=Path(folder)
    labels=root/'labels.csv'
    if not labels.is_file():raise FileNotFoundError(labels)
    ds=RADIalReady(str(root),difficult=True,load_camera=False)
    rows=dataset_index(ds)
    counts={x:sum(r['split']==x for r in rows) for x in ('train','val','test')}
    if min(counts.values())==0:raise ValueError(f'Official sequence lists have an empty split: {counts}')
    if not any(r['split']=='train' and r['difficulty']==0 for r in rows):
        raise ValueError('No easy training samples, unlike DeepWave source protocol')
    protocol={'source':'original DeepWave RADIalReady reader',
              'labels_sha256':sha_file(labels),'data_root':str(root),
              'split':'source SEQUENCES lists; no frame-level random splitting',
              'train_easy_only':bool(cfg['deepwave']['train_easy_only']),
              'val_easy_only':bool(cfg['deepwave']['val_easy_only']),
              'index_digest':sha_data(rows)}
    ensure_protocol(dest,protocol)
    manifest=dest/'sample_index.csv'
    if manifest.is_file() and read_csv(manifest)!=[{k:str(v) for k,v in r.items()} for r in rows]:
        raise RuntimeError('Index changed with same protocol; do not reuse output')
    atomic_csv(manifest,rows)
    atomic_csv(dest/'split_counts.csv',[{'split':k,'n_frames':v,
                'n_easy':sum(r['split']==k and r['difficulty']==0 for r in rows)} for k,v in counts.items()])
    if check_n:
        for i in range(min(check_n,len(ds))):
            ex=ds[i];r=np.asarray(ex['radar_fft']);y=np.asarray(ex['free'])
            if y.shape!=(256,224) or r.ndim!=3:
                raise ValueError(f'Frame {ex["sample_id"]}: radar={r.shape}, label={y.shape}')
            if not np.isfinite(r).all():raise ValueError('Non-finite radar')
    print('INDEX',counts,'source',labels,flush=True)
    return ds,rows,protocol


def indices(ds,records,split,easy_only):
    mapping={int(s):i for i,s in enumerate(ds.sample_ids)}
    ids=[mapping[int(r['sample_id'])] for r in records if r['split']==split
         and (not easy_only or r['difficulty']==0)]
    if not ids:raise ValueError(f'Empty {split} indices after difficulty filter')
    return ids


def pack(ds,batch_indices,device):
    batch=radial_collate([ds[i] for i in batch_indices])
    return batch['radar'].to(device,dtype=torch.float32),batch['free'].to(device,dtype=torch.float32),batch


def model_for(cfg,in_ch,device):
    return UNetSmall(int(in_ch),base=int(cfg['model']['base_channels']),
                     dropout_p=float(cfg['deepwave']['model_dropout'])).to(device)


def build_signature(cfg,proto,modelpath):
    return sha_data({'model':cfg['model'],'train':cfg['train'],'deepwave':cfg['deepwave'],
                     'split_protocol':proto,'code_sha256':sha_file(modelpath),
                     'training_driver_sha256':sha_file(Path(__file__))})


def validation(model,ds,ids,device,cfg):
    model.eval();batchsize=int(cfg['train']['batch_size']);acc=[];iou=[];f1=[];near=[]
    with torch.inference_mode():
        for start in range(0,len(ids),batchsize):
            x,y,_=pack(ds,ids[start:start+batchsize],device)
            logits=model(x)
            if logits.shape!=y.shape:raise ValueError(f'UNet output {logits.shape}, target {y.shape}')
            acc.append((float(F.binary_cross_entropy_with_logits(logits,y,reduction='sum').item()),y.numel()))
            pp=torch.sigmoid(logits).cpu().numpy()[:,0]
            gt=y.cpu().numpy()[:,0]
            for p,g in zip(pp,gt):
                m=compute_metrics_free_occ(p,g,thr=.5)
                iou.append(m['iou_free']);f1.append(m['f1_occ'])
                near.append(compute_metrics_free_occ(p[:124],g[:124],thr=.5)['iou_free'])
    return {'val_bce':sum(a for a,b in acc)/max(1,sum(b for a,b in acc)),
            'val_iou_free':float(np.mean(iou)),'val_iou_free_0_50m':float(np.mean(near)),
            'val_f1_occ':float(np.mean(f1)),'n_val':len(ids)}


def train(args,cfg,stop_after_batches=None):
    root=Path(args.run_root);ds,rows,proto=index_dataset(args.data_root,root/'index',cfg)
    train_ids=indices(ds,rows,'train',cfg['deepwave']['train_easy_only'])
    val_ids=indices(ds,rows,'val',cfg['deepwave']['val_easy_only'])
    out=root/'checkpoints';out.mkdir(parents=True,exist_ok=True)
    signature=build_signature(cfg,proto,Path(__file__).parent/'radial_edge_nav/src/models/unet_small.py')
    ensure_protocol(out,{'signature':signature,'purpose':'BCE Adam DeepWave UNetSmall',
                         'data_root':str(Path(args.data_root).resolve())})
    device=torch.device(args.device)
    seed_everything(cfg['seed'],cfg['train']['deterministic'])
    sample=ds[train_ids[0]]
    in_ch=sample['radar_fft'].shape[-1]
    model=model_for(cfg,in_ch,device)
    # Trainable parameter count and approximate convolutional FLOPs (per input).
    profile=root/'model_profile.json'
    if not profile.exists():
        macs=[0];hooks=[]
        def conv_hook(module, inputs, output):
            shape=tuple(output.shape); nout=int(np.prod(shape))
            kernel=int(np.prod(module.kernel_size));ich=int(module.in_channels/module.groups)
            macs[0]+=nout*ich*kernel
        for m in model.modules():
            if isinstance(m,(torch.nn.Conv2d,torch.nn.ConvTranspose2d)):
                hooks.append(m.register_forward_hook(conv_hook))
        was_training=model.training;model.eval()
        with torch.no_grad():
            sx,_,_=pack(ds,[train_ids[0]],device);model(sx)
        if was_training:model.train()
        for hook in hooks:hook.remove()
        atomic_json(profile,{'model':'UNetSmall','input_shape':[1,int(in_ch),256,224],
            'trainable_parameters':sum(x.numel() for x in model.parameters() if x.requires_grad),
            'conv_macs_approx_per_sample':int(macs[0]),
            'conv_flops_approx_per_sample':int(2*macs[0]),
            'note':'Approximation covers convolution/transposed convolution only; not complete FLOPs'})
    opt=torch.optim.Adam(model.parameters(),lr=float(cfg['train']['lr']),
                         weight_decay=float(cfg['train']['weight_decay']))
    bsz=int(cfg['train']['batch_size']);freq=int(cfg['train']['checkpoint_every_batches'])
    maxep=int(cfg['train']['epochs']);patience=int(cfg['train']['patience'])
    if min(bsz,freq,maxep,patience)<=0:raise ValueError('Training control must be positive')
    last=out/'last.pt';best=out/'best.pt'
    if last.exists():
        ck=torch.load(last,map_location=device,weights_only=False)
        if ck['signature']!=signature or ck['in_ch']!=in_ch:
            raise RuntimeError('Checkpoint source signature or radar channels mismatched')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);put_rng(ck['rng'])
        epoch=int(ck['epoch']);cursor=int(ck['batch_cursor']);loss_num=float(ck['loss_num'])
        nsamples=int(ck['nsamples']);best_score=float(ck['best_score']);best_epoch=int(ck['best_epoch'])
        bad=int(ck['bad']);history=ck['history']
        print(f'RESUME epoch={epoch} batch_cursor={cursor} best_epoch={best_epoch}',flush=True)
    else:
        epoch=1;cursor=0;loss_num=0.;nsamples=0;best_score=-1.;best_epoch=0;bad=0;history=[]

    def save_state():
        atomic_torch(last,{'signature':signature,'model':model.state_dict(),
                  'optimizer':opt.state_dict(),'rng':get_rng(),'epoch':epoch,
                  'batch_cursor':cursor,'loss_num':loss_num,'nsamples':nsamples,
                  'best_score':best_score,'best_epoch':best_epoch,'bad':bad,
                  'history':history,'in_ch':in_ch})
        atomic_csv(out/'training_history.csv',history,fields=[
            'epoch','train_bce','val_bce','val_iou_free','val_iou_free_0_50m',
            'val_f1_occ','best_score','best_epoch','bad_epochs'])
    total_batches=0
    while epoch<=maxep and bad<patience:
        # Epoch-specific permutation separate from global training RNG; minibatch cursor is restartable.
        perm=torch.randperm(len(train_ids),generator=torch.Generator().manual_seed(int(cfg['seed'])+1000003*epoch)).tolist()
        order=[train_ids[x] for x in perm]
        batches=[order[i:i+bsz] for i in range(0,len(order),bsz)]
        if cursor>len(batches):raise RuntimeError('Checkpoint cursor exceeds epoch length')
        model.train()
        for bi in range(cursor,len(batches)):
            x,y,_=pack(ds,batches[bi],device)
            opt.zero_grad(set_to_none=True)
            logits=model(x)
            if logits.shape!=y.shape:raise ValueError(f'Prediction shape {logits.shape} != label {y.shape}')
            loss=F.binary_cross_entropy_with_logits(logits,y)
            loss.backward();opt.step()
            loss_num+=float(loss.detach().item())*len(batches[bi]);nsamples+=len(batches[bi])
            cursor=bi+1;total_batches+=1
            if cursor%freq==0 or cursor==len(batches):save_state()
            if stop_after_batches and total_batches>=stop_after_batches:
                save_state();print('CONTROLLED INTERRUPTION: resume with the same command',flush=True)
                return None
        val=validation(model,ds,val_ids,device,cfg)
        score=val['val_iou_free_0_50m']
        improved=score>best_score+float(cfg['train'].get('min_delta',1.e-4))
        if improved:
            best_score=score;best_epoch=epoch;bad=0
            atomic_torch(best,{'signature':signature,'epoch':epoch,'model':model.state_dict(),
                        'in_ch':in_ch,'model_meta':{'base':int(cfg['model']['base_channels']),
                        'dropout_p':float(cfg['deepwave']['model_dropout'])},
                        'val_metrics':val,'cfg':cfg,
                        'note':'DeepWave original UNetSmall, BCE, Adam, ready-to-use RADIal'})
        else:bad+=1
        rec={'epoch':epoch,'train_bce':loss_num/max(1,nsamples),**val,
             'best_score':best_score,'best_epoch':best_epoch,'bad_epochs':bad}
        history.append(rec);print('EPOCH',rec,flush=True)
        epoch+=1;cursor=0;loss_num=0.;nsamples=0
        save_state()
    if not best.exists():raise RuntimeError('Training checkpoint best.pt missing')
    atomic_json(out/'training_completed.json',{'epochs_finished':len(history),
                'best_epoch':best_epoch,'best_iou_free_0_50m':best_score,
                'early_stopped':bad>=patience,'n_train':len(train_ids),'n_val':len(val_ids),
                'train_easy_only':cfg['deepwave']['train_easy_only'],
                'val_easy_only':cfg['deepwave']['val_easy_only']})
    return best


def load_speed_lookup(path):
    if not path:return {}
    with open(path,encoding='utf-8',newline='') as f:
        rd=csv.DictReader(f)
        if not {'sample_id','speed_mps'}.issubset(rd.fieldnames or []):
            raise ValueError('Speed CSV requires sample_id,speed_mps')
        out={}
        for r in rd:
            v=float(r['speed_mps'])
            if not np.isfinite(v) or v<0:raise ValueError('Invalid speed')
            sid=int(r['sample_id'])
            if sid in out:raise ValueError(f'Duplicate speed ID {sid}')
            out[sid]=v
        return out


def predict(args,cfg,ckpt=None):
    root=Path(args.run_root)
    ds,rows,index_proto=index_dataset(args.data_root,root/'index',cfg,check_n=0)
    test=indices(ds,rows,'test',False)
    checkpoint=Path(ckpt or root/'checkpoints'/'best.pt')
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    dev=torch.device(args.device)
    obj=torch.load(checkpoint,map_location=dev,weights_only=False)
    in_ch=int(obj['in_ch']);model=model_for(cfg,in_ch,dev)
    model.load_state_dict(obj['model']);model.eval()
    speed_lut=load_speed_lookup(getattr(args,'speed_csv',None))
    out=root/'predictions'
    ensure_protocol(out,{'checkpoint_sha256':sha_file(checkpoint),
                         'index_protocol':index_proto,'cfg_sha256':sha_data(cfg),'predict_driver_sha256':sha_file(Path(__file__)),
                         'speed_lookup_sha256':sha_file(args.speed_csv) if getattr(args,'speed_csv',None) else None,
                         'source_model':'radial_edge_nav.src.models.unet_small.UNetSmall',
                         'prediction_schema_version':2})
    runtime=[]
    meta_index={int(r['sample_id']):r for r in rows}
    for k,i in enumerate(test):
        sid=int(ds.sample_ids[i]);fid=f'{sid:06d}';p=out/f'{fid}.npz'
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                if z['p_occ'].shape!=(256,224) or z['gt_occ'].shape!=(256,224):
                    raise RuntimeError(f'Corrupt saved prediction {p}; remove and retry')
            if (out/f'{fid}.runtime.json').exists():
                continue
            # Power loss can occur between saving NPZ and its runtime receipt.
            # Recompute this frame so that no timing is fabricated.
            print(f'RECOVER missing runtime receipt for {fid}',flush=True)
        x,y,b=pack(ds,[i],dev)
        if x.shape[1]!=in_ch:raise ValueError(f'Input channels changed at {sid}')
        if dev.type=='cuda':torch.cuda.synchronize(dev)
        t0=time.perf_counter()
        with torch.inference_mode():p_free=torch.sigmoid(model(x))
        if dev.type=='cuda':torch.cuda.synchronize(dev)
        ms=1000*(time.perf_counter()-t0)
        arrays={'p_occ':(1-p_free[0,0].cpu().numpy()).astype(np.float32),
                'gt_occ':(1-y[0,0].cpu().numpy()).astype(np.float32),
                'sequence_id':np.array(meta_index[sid]['sequence_id']),
                'difficulty':np.int32(meta_index[sid]['difficulty'])}
        if sid in speed_lut:arrays['speed_mps']=np.float32(speed_lut[sid])
        atomic_npz(p,**arrays)
        atomic_json(out/f'{fid}.runtime.json',{'frame_id':fid,'inference_ms':ms,
                    'speed_origin':'measured_lookup' if sid in speed_lut else 'missing',
                    'radar_shape':list(x.shape[1:]),'model':'DeepWave UNetSmall'})
        if (k+1)%50==0:print('PREDICT',k+1,'/',len(test),flush=True)
    predicted={p.stem for p in out.glob('*.npz')}
    wanted={f'{int(ds.sample_ids[i]):06d}' for i in test}
    if predicted != wanted:raise RuntimeError(f'Prediction inventory differs: missing={wanted-predicted}, extra={predicted-wanted}')
    for i in test:
        sid=int(ds.sample_ids[i]);fid=f'{sid:06d}'
        meta=out/f'{fid}.runtime.json'
        if not meta.exists():raise RuntimeError(f'Missing runtime record {meta}')
        rec=json.loads(meta.read_text())
        runtime.append({'frame_id':fid,'inference_ms':rec['inference_ms'],
                        'speed_origin':rec['speed_origin']})
    atomic_csv(out/'inference_per_frame.csv',runtime)
    atomic_json(out/'prediction_completed.json',{'n_test_frames':len(test),
                'mean_inference_ms':float(np.mean([r['inference_ms'] for r in runtime])),
                'warning':'Timing excludes file load, projection and planner; CPU/GPU needs reporting'})
    print('PREDICT DONE',len(test),'frames',flush=True)
    return out


@contextmanager
def run_lock(run_root):
    """OS-released lock prevents two workers from corrupting one run directory."""
    folder=Path(run_root);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'.run.lock'
    with open(path,'a+b') as fh:
        if os.name=='nt':
            import msvcrt
            fh.seek(0);fh.write(b'\0');fh.flush();fh.seek(0)
            try:msvcrt.locking(fh.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise RuntimeError(f'Another process holds {path}') from e
            try:yield
            finally:
                fh.seek(0);msvcrt.locking(fh.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try:fcntl.flock(fh.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as e:raise RuntimeError(f'Another process holds {path}') from e
            try:yield
            finally:fcntl.flock(fh.fileno(),fcntl.LOCK_UN)


def prepare_env(root,cfg,command):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    meta=root/'environment.json'
    if not meta.exists():atomic_json(meta,{'python':sys.version,'torch':torch.__version__,
        'platform':platform.platform(),'cuda_available':torch.cuda.is_available(),
        'cuda_device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'code':'DeepWave source UNetSmall + paper-aligned revision tools'})
    cf=root/'config_frozen.yaml'
    text=yaml.safe_dump(cfg,sort_keys=True,allow_unicode=True)
    if cf.exists() and cf.read_text(encoding='utf-8')!=text:
        raise RuntimeError(f'Frozen configuration changed in {root}; use NEW --run-root')
    if not cf.exists():cf.write_text(text,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--data-root',required=True,help='RADIal ready-to-use folder containing labels.csv, radar_FFT, radar_Freespace')
    p.add_argument('--run-root',default='runs/deepwave_paper_01')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--speed-csv',default=None,help='Measured frame speeds: sample_id,speed_mps; absent in attached code')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('check')
    a=sub.add_parser('train');a.add_argument('--stop-after-batches',type=int,default=None,help='For testing recovery only')
    sub.add_parser('predict')
    a=sub.add_parser('episodes');a.add_argument('--n',type=int,default=300);a.add_argument('--assumed-speed',type=float,default=None)
    a=sub.add_parser('benchmark');a.add_argument('--episode-csv',default=None)
    a.add_argument('--predictions',default=None,help='External FFT-RadNet NPZ cache for baseline comparisons')
    a.add_argument('--benchmark-out',default=None,help='Separate directory for alternative backbone')
    a.add_argument('--endpoint-mode',choices=('gt','pred','fixed','both'),default='both')
    a.add_argument('--assumed-speed',type=float,default=None)
    a.add_argument('--suites',nargs='+',choices=['main','projection','inflation','outside_policy','threshold','lambda','speed_cost_only'],default=None)
    a=sub.add_parser('map-eval')
    a.add_argument('--predictions',default=None)
    a.add_argument('--map-out',default=None)
    a.add_argument('--method-name',default='DeepWave_UNetSmall_retrained')
    sub.add_parser('calibration')
    v=sub.add_parser('vehicle-audit')
    v.add_argument('--episode-csv',default=None)
    v.add_argument('--endpoint-mode',choices=('gt','pred','fixed'),default='fixed')
    v.add_argument('--assumed-speed',type=float,default=None)
    v.add_argument('--tracking-speed',type=float,default=3.)
    v.add_argument('--vehicle-out',default=None)
    t=sub.add_parser('temporal-replay')
    t.add_argument('--registered-pairs',required=True,help='Explicitly aligned 200x200 Cartesian map pairs CSV')
    t.add_argument('--temporal-out',default=None)
    t.add_argument('--max-registration-rms',type=float,default=.2)
    t.add_argument('--assumed-speed',type=float,default=5.)
    sub.add_parser('plots')
    sub.add_parser('audit')
    a=sub.add_parser('all');a.add_argument('--n',type=int,default=300)
    a.add_argument('--assumed-speed',type=float,default=None)
    a.add_argument('--episode-csv',default=None,help='Original 300-episode CSV, if available; never inferred from paper')
    args=p.parse_args()
    cfg=cfgload(args.config)
    with run_lock(args.run_root):
        prepare_env(args.run_root,cfg,args.command)
        root=Path(args.run_root)
        if args.command=='check':
            index_dataset(args.data_root,root/'index',cfg)
            return
        if args.command in ('train','all'):
            checkpoint=train(args,cfg,getattr(args,'stop_after_batches',None))
            if args.command=='train':return
            if checkpoint is None:raise RuntimeError('Training paused. Re-run identical command to resume.')
        if args.command in ('predict','all'):
            predict(args,cfg,ckpt=checkpoint if args.command=='all' else None)
            if args.command=='predict':return
        preds=Path(getattr(args,'predictions',None) or root/'predictions')
        if args.command in ('episodes','all'):
            from radial_tiv.episode_generation import generate
            episodes=root/'episodes.csv'
            if args.command=='all' and args.episode_csv:
                # Snapshot a supplied original 300-episode manifest for audit; never edit source.
                supplied=Path(args.episode_csv).resolve()
                if not supplied.is_file():raise FileNotFoundError(supplied)
                from radial_tiv.io import atomic_bytes
                from radial_tiv.benchmark import read_episodes
                read_episodes(supplied)
                origin=root/'episode_source.json'
                identity={'source':str(supplied),'sha256':sha_file(supplied),'mode':'provided_fixed_manifest'}
                if origin.exists() and json.loads(origin.read_text(encoding='utf-8'))!=identity:
                    raise RuntimeError('Original episode list changed; use a different --run-root')
                if episodes.exists() and sha_file(episodes)!=identity['sha256']:
                    raise RuntimeError('Existing episode file differs from supplied original')
                if not episodes.exists():atomic_bytes(episodes,lambda f:f.write(supplied.read_bytes()))
                atomic_json(origin,identity)
            elif not episodes.exists():
                generate(cfg,preds,episodes,n=args.n,seed=int(cfg['seed']),assumed_speed=args.assumed_speed)
            else:
                import json
                sidecar=episodes.with_suffix('.json')
                if sidecar.exists():
                    info=json.loads(sidecar.read_text(encoding='utf-8'))
                    if info['n']!=args.n or info['assumed_speed_mps']!=args.assumed_speed or info['seed']!=int(cfg['seed']):
                        raise RuntimeError('Episode generation parameters changed; use NEW --run-root')
                elif not (args.command=='all' and args.episode_csv):
                    raise RuntimeError('Existing generated episode CSV has no provenance sidecar')
            if args.command=='episodes':return
        else:
            episodes=Path(getattr(args,'episode_csv',None) or root/'episodes.csv')
        if args.command in ('benchmark','all'):
            from radial_tiv.revision import revision_benchmark
            modes=['fixed','pred'] if args.command=='all' or args.endpoint_mode=='both' else [args.endpoint_mode]
            benchmark_out=Path(getattr(args,'benchmark_out',None) or root/'benchmark')
            for mode in modes:
                summary=revision_benchmark(cfg,preds,episodes,benchmark_out/mode,mode,
                    getattr(args,'assumed_speed',None),getattr(args,'suites',None))
                print('BENCHMARK',mode,len(summary),'conditions',flush=True)
            if args.command=='benchmark':return
        if args.command in ('map-eval','all'):
            from radial_tiv.revision import eval_maps
            summary=eval_maps(cfg,preds,None,Path(getattr(args,'map_out',None) or root/'map_eval'),
                              method_name=getattr(args,'method_name','DeepWave_UNetSmall_retrained'))
            print('MAP EVAL',len(summary),'groups',flush=True)
            if args.command=='map-eval':return
        if args.command in ('calibration','all'):
            from radial_tiv.calibration import evaluate_map_diagnostics
            summary=evaluate_map_diagnostics(cfg,preds,root/'index'/'sample_index.csv',root/'calibration')
            print('CALIBRATION',summary,flush=True)
            if args.command=='calibration':return
        if args.command=='vehicle-audit':
            from radial_tiv.vehicle import vehicle_audit
            summaries=vehicle_audit(cfg,preds,args.episode_csv or root/'episodes.csv',
                args.vehicle_out or root/'vehicle'/'gt',endpoint_mode=args.endpoint_mode,
                assumed_speed=args.assumed_speed,tracking_speed_mps=args.tracking_speed)
            print('VEHICLE',summaries,flush=True)
            return
        if args.command=='temporal-replay':
            from radial_tiv.temporal import temporal_replay
            result=temporal_replay(cfg,args.registered_pairs,args.temporal_out or root/'temporal',
                max_registration_rms_m=args.max_registration_rms,assumed_speed_mps=args.assumed_speed)
            print('TEMPORAL',len(result),'summary rows',flush=True)
            return
        if args.command in ('plots','all'):
            from radial_tiv.plots import make_plots
            make_plots(root/'benchmark'/('fixed' if (root/'benchmark'/'fixed').is_dir() else 'gt'),root/'figures')
            from radial_tiv.plots import make_qualitative
            if (root/'episodes.csv').exists() and (root/'benchmark'/('fixed' if (root/'benchmark'/'fixed').is_dir() else 'gt')/'per_episode.csv').exists():
                make_qualitative(preds,root/'episodes.csv',root/'benchmark'/('fixed' if (root/'benchmark'/'fixed').is_dir() else 'gt'),cfg,root/'figures')
            if args.command=='plots':return
        if args.command in ('audit','all'):
            from radial_tiv.audit import audit
            findings=audit(root)
            for r in findings:print('AUDIT',r['status'],r['check'],r['detail'],flush=True)
            if any(r['status']=='FAIL' for r in findings):raise RuntimeError('Audit has failed. See audit_findings.csv')


if __name__=='__main__':main()
