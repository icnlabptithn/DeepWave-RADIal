"""BCE U-Net training with true minibatch-level, crash-safe resume.

Uninterrupted and resumed CPU runs are bit-identical when source and environment
are unchanged.  GPU determinism is requested, but cross-device/driver bitwise
identity is not guaranteed.
"""
from __future__ import annotations
from pathlib import Path
import os
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from .data import Prepared,validate_splits
from .io import atomic_torch,atomic_csv,atomic_json,sha_data,sha_file
from .model import CompactUNet


def seed_all(seed,deterministic=True):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True,warn_only=False)


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'torch_cpu':torch.get_rng_state(),
            'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch_cpu'])
    if s['torch_cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(s['torch_cuda'])


def build(cfg,device):
    if cfg['model']['name']!='compact_unet':raise ValueError('Only compact_unet is supported')
    return CompactUNet(int(cfg['data']['input_channels']),int(cfg['model']['base_channels'])).to(device)


def load_ckpt(path,device='cpu'):
    # Only load trusted checkpoints produced locally, never arbitrary untrusted files.
    return torch.load(path,map_location=device,weights_only=False)


def evaluate_val(model,dataset,device,near_rows=124,batch_size=8):
    model.eval();tp=fp=fn=0;loss_sum=0.;samples=0
    with torch.inference_mode():
        for pos in range(0,len(dataset),batch_size):
            items=[dataset[k] for k in range(pos,min(pos+batch_size,len(dataset)))]
            x=torch.from_numpy(np.stack([t[0] for t in items])).to(device)
            y=torch.from_numpy(np.stack([t[1] for t in items])[:,None]).to(device)
            logits=model(x);loss=float(F.binary_cross_entropy_with_logits(logits,y,reduction='sum').item())
            samples+=y.numel();loss_sum+=loss
            pred_free=torch.sigmoid(logits[:,:,:near_rows,:])<0.5
            gt_free=y[:,:,:near_rows,:]<0.5
            tp+=int((pred_free&gt_free).sum());fp+=int((pred_free&~gt_free).sum());fn+=int((~pred_free&gt_free).sum())
    return {'val_bce':loss_sum/max(samples,1),'val_iou_free_near':tp/max(tp+fp+fn,1),'tp_free':tp,'fp_free':fp,'fn_free':fn}


def training_signature(cfg,split_dir,prepared_manifest):
    return sha_data({'model':cfg['model'],'data':cfg['data'],'train':cfg['train'], 'seed':cfg['seed'],
             'split_sha':{x:sha_file(Path(split_dir)/f'{x}.txt') for x in ('train','val','test')},
             'prepared_manifest_sha':sha_file(prepared_manifest)})


def train(cfg,prepared,split_dir,out,device=None,stop_after_batches=None):
    split=validate_splits(split_dir,Path(prepared)/'prepared_manifest.csv')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    signature=training_signature(cfg,split_dir,Path(prepared)/'prepared_manifest.csv')
    cfg_file=out/'train_protocol.json'
    spec={'signature':signature,'config':cfg, 'source':'retrained model; architecture/preprocessing choices must be disclosed'}
    if cfg_file.exists():
        import json
        if json.loads(cfg_file.read_text(encoding='utf-8'))!=spec:
            raise RuntimeError('Checkpoint directory belongs to a different experiment. Choose new --out.')
    else:
        if (out/'last.pt').exists():raise RuntimeError('Checkpoint lacks training protocol')
        atomic_json(cfg_file,spec)
    d=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    seed_all(int(cfg['seed']),bool(cfg['train'].get('deterministic',True)))
    model=build(cfg,d); opt=torch.optim.Adam(model.parameters(),lr=float(cfg['train']['lr']),weight_decay=float(cfg['train']['weight_decay']))
    train_ds=Prepared(prepared,split['train'],cfg);val_ds=Prepared(prepared,split['val'],cfg)
    bsize=int(cfg['train']['batch_size']);save_every=int(cfg['train']['checkpoint_every_batches'])
    if bsize<1 or save_every<1:raise ValueError('batch size and checkpoint frequency must be positive')
    last=out/'last.pt';best_path=out/'best.pt'
    if last.exists():
        ck=load_ckpt(last,device=d)
        if ck['signature']!=signature:raise RuntimeError('Checkpoint signature mismatch')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        restore_rng(ck['rng']);epoch=int(ck['epoch']);next_batch=int(ck['next_batch'])
        acc=float(ck['train_loss_sum']);count=int(ck['train_pixels']);best=float(ck['best']);bad=int(ck['bad']);history=list(ck['history'])
        print(f'RESUME epoch={epoch} next_batch={next_batch} best={best:.6f}',flush=True)
    else:
        epoch=1;next_batch=0;acc=0.;count=0;best=-1.;bad=0;history=[]
    def persist(e,pos,loss_sum,pixels,metric_best,bad_epochs,records):
        atomic_torch(last,{'signature':signature,'model':model.state_dict(),'optimizer':opt.state_dict(),
            'rng':rng_state(),'epoch':e,'next_batch':pos,'train_loss_sum':loss_sum,
            'train_pixels':pixels,'best':metric_best,'bad':bad_epochs,'history':records})
        atomic_csv(out/'train_history.csv',records,fields=['epoch','train_bce','val_bce','val_iou_free_near','best_iou','bad_epochs','epoch_sec'])
    max_epochs=int(cfg['train']['epochs']);patience=int(cfg['train']['patience']);total_batches_seen=0
    if epoch>max_epochs or bad>=patience:
        print('Already completed/early-stopped; no re-training.');return best_path
    while epoch<=max_epochs and bad<patience:
        # RNG permutation is independent of training RNG to enable mid-epoch restart.
        gen=torch.Generator().manual_seed(int(cfg['seed'])+1000003*epoch)
        order=torch.randperm(len(train_ds),generator=gen).tolist()
        batches=[order[i:i+bsize] for i in range(0,len(order),bsize)]
        if next_batch>len(batches):raise ValueError('Checkpoint batch_cursor invalid')
        t0=time.perf_counter();model.train()
        for bi in range(next_batch,len(batches)):
            elements=[train_ds[i] for i in batches[bi]]
            x=torch.from_numpy(np.stack([z[0] for z in elements])).to(d)
            y=torch.from_numpy(np.stack([z[1] for z in elements])[:,None]).to(d)
            logits=model(x);loss=F.binary_cross_entropy_with_logits(logits,y)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            n=y.numel();acc+=float(loss.detach().item())*n;count+=n
            next_batch=bi+1;total_batches_seen+=1
            if next_batch%save_every==0 or next_batch==len(batches):persist(epoch,next_batch,acc,count,best,bad,history)
            if stop_after_batches is not None and total_batches_seen>=stop_after_batches:
                persist(epoch,next_batch,acc,count,best,bad,history)
                print(f'DEBUG PREEMPTION after {total_batches_seen} minibatches; resume by repeating command.',flush=True)
                return None
        val=evaluate_val(model,val_ds,d,near_rows=int(cfg['train']['near_rows']),batch_size=bsize)
        metric=float(val['val_iou_free_near'])
        if metric>best+1e-10:
            best=metric;bad=0
            atomic_torch(best_path,{'signature':signature,'model':model.state_dict(),
                        'epoch':epoch,'val_metrics':val,'architecture':cfg['model'],'data_config':cfg['data']})
        else:bad+=1
        record={'epoch':epoch,'train_bce':acc/max(count,1),'val_bce':val['val_bce'],
                'val_iou_free_near':metric,'best_iou':best,'bad_epochs':bad,
                'epoch_sec':round(time.perf_counter()-t0,3)}
        history.append(record);print('EPOCH',record,flush=True)
        epoch+=1;next_batch=0;acc=0.;count=0
        persist(epoch,next_batch,acc,count,best,bad,history)
    atomic_json(out/'train_completed.json',{'epochs_run':len(history),'best_iou_free_near':best,
              'best_checkpoint':str(best_path),'early_stopped':bad>=patience})
    print('Training completed; best checkpoint',best_path,flush=True)
    return best_path
