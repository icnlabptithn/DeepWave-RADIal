"""Strict import contract; no silent resizing, polarity inversion or splitting by frame."""
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
from PIL import Image
from .io import read_csv,atomic_npz,atomic_csv,atomic_json,sha_file

_VALID=re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')

def check_frame_id(fid):
    if not _VALID.fullmatch(fid) or '..' in fid:raise ValueError(f'Unsafe frame_id: {fid!r}')

def array_from(path,key):
    path=Path(path)
    if not path.exists():raise FileNotFoundError(path)
    if path.suffix.lower()=='.npy':return np.load(path,allow_pickle=False)
    if path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as z:
            if key not in z.files:raise ValueError(f'{path}: missing NPZ key {key!r}; available: {z.files}')
            return z[key]
    if path.suffix.lower() in ('.png','.tif','.tiff'):return np.asarray(Image.open(path))
    raise ValueError(f'{path}: supported .npy / .npz / .png / .tif')

def import_manifest(manifest, dest, cfg, limit=None):
    rows=read_csv(manifest)
    if not rows:raise ValueError('Empty source manifest')
    required={'frame_id','sequence_id','radar_path','label_path'}
    if not required.issubset(rows[0]):raise ValueError(f'Missing columns {required-set(rows[0])}')
    root=Path(manifest).resolve().parent;dest=Path(dest)
    # Freeze import choices before first output file, so even mid-import
    # power-loss recovery cannot reuse stale tensors with new preprocessing.
    import json
    source_proto={'source_manifest_sha256':sha_file(manifest), 'data_config':cfg['data']}
    source_protocol_path=dest/'_import_protocol.json'
    if source_protocol_path.exists():
        if json.loads(source_protocol_path.read_text(encoding='utf-8'))!=source_proto:
            raise RuntimeError('Prepared directory belongs to different source/config. Use NEW output path.')
    else:
        if (dest/'radar').exists() or (dest/'labels').exists():
            raise RuntimeError('Prepared directory has tensors but no import protocol; do not silently reuse.')
        atomic_json(source_protocol_path,source_proto)
    dc=cfg['data'];h=int(dc['height']);w=int(dc['width']);c=int(dc['input_channels'])
    layout=dc['radar_layout'];semantics=dc['label_semantics'];norm=dc['radar_preprocessing']
    if layout not in ('chw','hwc'):raise ValueError('radar_layout must be chw or hwc')
    if semantics not in ('free_space','occupancy'):raise ValueError('Label semantics must be explicit')
    if norm not in ('none','log1p_abs'):raise ValueError('Unknown radar_preprocessing')
    used=[];allframes={r['frame_id'] for r in rows}
    if len(allframes)!=len(rows):raise ValueError('Duplicate frame_id in manifest')
    if limit is not None:rows=rows[:limit]
    for row in rows:
        fid=row['frame_id'];check_frame_id(fid)
        sequence=row['sequence_id']
        if not sequence:raise ValueError(f'{fid}: sequence_id missing; cannot guard temporal leakage')
        rdest=dest/'radar'/f'{fid}.npz';ldest=dest/'labels'/f'{fid}.npz'
        def location(value):
            p=Path(value)
            return p if p.is_absolute() else root/p
        if not (rdest.exists() and ldest.exists()):
            radar=np.asarray(array_from(location(row['radar_path']),dc['radar_key']))
            if radar.ndim==2:radar=radar[None] if layout=='chw' else radar[:,:,None]
            if radar.ndim!=3:raise ValueError(f'{fid}: radar shape {radar.shape} not 3D')
            if layout=='hwc':radar=np.moveaxis(radar,-1,0)
            if radar.shape!=(c,h,w):raise ValueError(f'{fid}: radar {radar.shape}, expected {(c,h,w)}; no implicit resize')
            if np.iscomplexobj(radar):
                if norm!='log1p_abs':raise ValueError(f'{fid}: complex radar needs explicit log1p_abs')
                radar=np.abs(radar)
            radar=np.asarray(radar,dtype=np.float32)
            if norm=='log1p_abs':radar=np.log1p(np.abs(radar))
            if not np.isfinite(radar).all():raise ValueError(f'{fid}: NaN/Inf radar')
            label=np.squeeze(array_from(location(row['label_path']),dc['label_key']))
            if label.shape!=(h,w):raise ValueError(f'{fid}: label {label.shape}, expected {(h,w)}; no alignment inferred')
            unique=np.unique(label)
            if not np.all(np.isin(unique,[0,1,255])):raise ValueError(f'{fid}: labels must be binary 0/1 or 0/255, values {unique[:15]}')
            y=(label>0).astype(np.float32)
            occ=(1-y) if semantics=='free_space' else y
            speed=row.get('speed_mps','').strip()
            values={'radar':radar};labels={'gt_occ':occ.astype(np.float32)}
            if speed:
                speed=float(speed)
                if not np.isfinite(speed) or speed<0:raise ValueError(f'{fid}: speed invalid')
                values['speed_mps']=np.float32(speed);labels['speed_mps']=np.float32(speed)
            atomic_npz(rdest,**values);atomic_npz(ldest,**labels)
        # Check existing outputs, not merely their presence, before skipping.
        with np.load(rdest,allow_pickle=False) as a,np.load(ldest,allow_pickle=False) as b:
            if a['radar'].shape!=(c,h,w) or b['gt_occ'].shape!=(h,w):
                raise ValueError(f'{fid}: stale output shape; use fresh output directory')
        used.append({'frame_id':fid,'sequence_id':sequence,'speed_mps':row.get('speed_mps',''),
                     'radar_path':row['radar_path'],'label_path':row['label_path']})
        if len(used)%100==0:print(f'Prepared {len(used)}/{len(rows)} frames',flush=True)
    atomic_csv(dest/'prepared_manifest.csv',used)
    atomic_json(dest/'preparation.json',{'source_manifest':str(Path(manifest).resolve()),'source_manifest_sha256':sha_file(manifest),
                'config_data':cfg['data'],'n_frames':len(used),'note':'No automatic geometric conversion of raw ADC; radar tensors/labels must already be aligned.'})
    return used

def split_sequences(prepared_manifest, out, seed=2026, ratios=(.7,.15,.15), force=False):
    rows=read_csv(prepared_manifest);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    import json
    identity={'seed':seed,'ratios':list(ratios),'prepared_manifest_sha256':sha_file(prepared_manifest)}
    identity_path=out/'_split_identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding='utf-8'))!=identity:
            raise RuntimeError('Split output belongs to a different seed/source; use a NEW split directory')
    else:
        if any(out.iterdir()):
            raise RuntimeError('Split output has files but no identity; refuse unsafe reuse')
        atomic_json(identity_path,identity)
    files=[out/f'{v}.txt' for v in ('train','val','test')]
    if all(f.exists() for f in files) and (out/'split_protocol.json').exists() and not force:
        validate_splits(out,prepared_manifest)
        return {v:(out/f'{v}.txt').read_text().splitlines() for v in ('train','val','test')}
    groups={}
    for row in rows:groups.setdefault(row['sequence_id'],[]).append(row['frame_id'])
    if len(groups)<3:raise ValueError('At least 3 distinct sequence_id groups required for disjoint train/val/test')
    seq=sorted(groups);rng=np.random.default_rng(seed);rng.shuffle(seq)
    n=len(seq);ntrain=max(1,int(round(n*ratios[0])));nval=max(1,int(round(n*ratios[1])))
    if ntrain+nval>=n:ntrain=max(1,n-2);nval=1
    which={'train':seq[:ntrain],'val':seq[ntrain:ntrain+nval],'test':seq[ntrain+nval:]}
    result={}
    for split,ids in which.items():
        result[split]=sorted(fid for s in ids for fid in groups[s])
        f=out/f'{split}.txt';tmp=f.with_suffix('.txt.partial');tmp.write_text('\n'.join(result[split])+'\n',encoding='utf-8');tmp.replace(f)
    atomic_csv(out/'split_manifest.csv',[{'sequence_id':s,'split':k,'frames':len(groups[s])} for k,v in which.items() for s in v])
    atomic_json(out/'split_protocol.json',{**identity,'counts':{k:len(v) for k,v in result.items()}})
    validate_splits(out,prepared_manifest)
    return result

def validate_splits(folder,prepared_manifest):
    folder=Path(folder)
    ids={k:[s.strip() for s in (folder/f'{k}.txt').read_text(encoding='utf-8').splitlines() if s.strip()] for k in ('train','val','test')}
    all_ids=[x for v in ids.values() for x in v]
    if len(all_ids)!=len(set(all_ids)) or not all(ids.values()):raise ValueError('Empty or overlapping split')
    records=read_csv(prepared_manifest);lookup={r['frame_id']:r['sequence_id'] for r in records}
    if set(all_ids)!=set(lookup):raise ValueError('Split IDs do not match prepared manifest (possible stale import)')
    groups={k:{lookup[v] for v in vv} for k,vv in ids.items()}
    for a,b in (('train','val'),('train','test'),('val','test')):
        if groups[a]&groups[b]:raise ValueError(f'Sequence leakage between {a} and {b}')
    return ids

class Prepared:
    def __init__(self,root,ids,cfg):
        self.root=Path(root);self.ids=list(ids);self.cfg=cfg
    def __len__(self):return len(self.ids)
    def __getitem__(self,k):
        fid=self.ids[k]
        with np.load(self.root/'radar'/f'{fid}.npz',allow_pickle=False) as a: x=np.asarray(a['radar'],dtype=np.float32)
        with np.load(self.root/'labels'/f'{fid}.npz',allow_pickle=False) as b:y=np.asarray(b['gt_occ'],dtype=np.float32)
        d=self.cfg['data']
        if x.shape!=(int(d['input_channels']),int(d['height']),int(d['width'])) or y.shape!=tuple([int(d['height']),int(d['width'])]):
            raise ValueError(f'Corrupt/incorrect shape for frame={fid}')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any((y!=0)&(y!=1)):raise ValueError('Invalid frame values')
        return x,y,fid
