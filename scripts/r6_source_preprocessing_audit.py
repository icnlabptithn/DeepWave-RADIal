#!/usr/bin/env python3
"""Audit DeepWave/RADIal preprocessing, channel definition and split provenance.

This audits ACTUAL data/paths; does not infer any missing FFT sensor calibration.
The source-defined sequence lists are not proof that a released FFT checkpoint
was trained on exactly the same sequences.
"""
from __future__ import annotations
import argparse
import sys
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload, dataset_index, run_lock
from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_tiv.io import read_csv,atomic_csv,atomic_json,sha_file,ensure_protocol

ROOT=Path(__file__).resolve().parents[1]
VERSION='r6_source_preprocessing_2'

def check_input_label_layout(raw_shape, x_shape, label_shape, expected_label_shape):
    """Return explicit shape diagnostics for DIFFERENT radar and label tensors.

    Complex raw FFT HWC is split into real and imaginary channels without a
    spatial resize. Only the free-space label has output size Hp x Wp.
    """
    issues = []
    if len(raw_shape) != 3:
        return ['raw_radar_not_3D_HWC']
    expected_input = (int(raw_shape[0]), int(raw_shape[1]), 2 * int(raw_shape[2]))
    if tuple(x_shape) != expected_input:
        issues.append('radar_input_shape_mismatch: expected %s, got %s' % (expected_input, tuple(x_shape)))
    if tuple(label_shape) != tuple(expected_label_shape):
        issues.append('free_space_label_shape_mismatch: expected %s, got %s' %
                      (tuple(expected_label_shape), tuple(label_shape)))
    return issues


def parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--data-root',required=True,help='RADIal ready-to-use: labels.csv, radar_FFT, radar_Freespace')
    p.add_argument('--multi-seed-root',required=True,help='seed_0000/predictions, etc')
    p.add_argument('--sample-index',required=True,help='DeepWave-generated seed_0000/index/sample_index.csv')
    p.add_argument('--out-root',required=True)
    p.add_argument('--sample-count',type=int,default=36,help='Number of frames to LOAD; 0 loads ALL frames')
    p.add_argument('--verify-checkpoints',action='store_true',help='Verify best.pt SHA matches prediction protocol')
    return p.parse_args()

def selected(rows,count):
    if count<0:raise ValueError('sample-count must be >=0')
    if count==0 or count>=len(rows):return list(rows)
    # At least one frame per split, then random reproducible residual selection.
    rng=np.random.default_rng(62626)
    chosen={}
    for split in ['train','val','test']:
        pool=[r for r in rows if r['split']==split]
        if pool:
            item=pool[int(rng.integers(len(pool)))];chosen[item['frame_id']]=item
    remaining=[r for r in rows if r['frame_id'] not in chosen]
    take=min(max(0,count-len(chosen)),len(remaining))
    if take:
        for j in rng.choice(len(remaining),size=take,replace=False):
            r=remaining[int(j)];chosen[r['frame_id']]=r
    return sorted(chosen.values(),key=lambda x:x['frame_id'])

def source_split_rows(ds):
    rows=dataset_index(ds)
    if len(rows)!=len({r['frame_id'] for r in rows}):raise RuntimeError('Repeated frame_id')
    # The original CSV can have multiple objects/rows per sample. A sample
    # must not occur in multiple sequences or have conflicting difficulty.
    errors=[]
    for sid in ds.sample_ids:
        entries=ds.labels[ds.label_dict[int(sid)]]
        seqs={str(s) for s in entries[:,14]}
        if len(seqs)!=1:errors.append(f'frame {sid} belongs to multiple sequence names: {seqs}')
    if errors:raise RuntimeError('\n'.join(errors[:15]))
    return rows

def inventory(data_root,ds,rows,paths,count,verify_checkpoints,out,expected_label_shape):
    issues=[]; samples=[]; model_contract=[]
    selected_rows=selected(rows,count)
    required_test={r['frame_id'] for r in rows if r['split']=='test'}
    # Record existence for all indexed samples; detailed tensor audit on selection.
    missing=[]
    for r in rows:
        fid=r['frame_id']
        if not (data_root/'radar_FFT'/('fft_'+fid+'.npy')).is_file():missing.append((fid,'missing_raw_radar'))
        if not (data_root/'radar_Freespace'/('freespace_'+fid+'.png')).is_file():missing.append((fid,'missing_raw_label'))
    for fid,reason in missing:issues.append(dict(frame_id=fid,issue=reason))
    for directory in paths:
        seed=directory.parent.name
        got={f.stem for f in directory.glob('*.npz')}
        extra=got-required_test;miss=required_test-got
        for fid in sorted(extra):issues.append(dict(frame_id=fid,issue=f'{seed}: extra prediction ID'))
        for fid in sorted(miss):issues.append(dict(frame_id=fid,issue=f'{seed}: missing test prediction'))
        proto_path=directory/'_protocol.json'
        if not proto_path.is_file():raise RuntimeError('Prediction provenance missing: '+str(proto_path))
        proto=json.loads(proto_path.read_text(encoding='utf8'))
        current={'seed':seed,'model_source':proto.get('source_model'),
                 'prediction_schema_version':proto.get('prediction_schema_version'),
                 'checkpoint_sha256_declared':proto.get('checkpoint_sha256'),
                 'checkpoint_sha256_verified':'not_checked',
                 'model_profile_channels':'not_available'}
        model_profile=directory.parent/'model_profile.json'
        if model_profile.exists():
            obj=json.loads(model_profile.read_text(encoding='utf8'))
            current['model_profile_channels']=obj.get('input_shape',[None,None])[1]
        else:
            issues.append(dict(frame_id='',issue=f'{seed}: model_profile.json missing; trained input channels not confirmed'))
        checkpoint=directory.parent/'checkpoints'/'best.pt'
        if verify_checkpoints:
            if not checkpoint.is_file():issues.append(dict(frame_id='',issue=f'{seed}: missing best.pt for checkpoint audit'))
            elif sha_file(checkpoint)!=proto.get('checkpoint_sha256'):
                issues.append(dict(frame_id='',issue=f'{seed}: checkpoint SHA differs from prediction protocol'))
            else: current['checkpoint_sha256_verified']='PASS'
        model_contract.append(current)
    partdir=Path(out)/'audit_parts';partdir.mkdir(exist_ok=True)
    for idx,r in enumerate(selected_rows):
        fid=r['frame_id'];sid=int(r['sample_id']);ds_i=ds.sample_ids.index(sid)
        partfile=partdir/(fid+'.json')
        radarpath=data_root/'radar_FFT'/('fft_'+fid+'.npy')
        labelpath=data_root/'radar_Freespace'/('freespace_'+fid+'.png')
        radarhash=sha_file(radarpath);labelhash=sha_file(labelpath)
        current_hashes={'radar':radarhash,'label':labelhash}
        if r['split']=='test':
            for directory in paths:
                predpath=directory/(fid+'.npz')
                if predpath.is_file():
                    current_hashes['prediction_'+directory.parent.name]=sha_file(predpath)
        if partfile.is_file():
            part=json.loads(partfile.read_text(encoding='utf8'))
            if part.get('audit_version')!=VERSION:
                raise RuntimeError('Obsolete audit part from R6 v1: '+str(partfile)+'. Do not copy stale cache; use fresh output directory.')
            if part.get('source_hashes')!=current_hashes:
                raise RuntimeError('Raw data changed since audit partial file: '+fid)
            samples.append(part['sample']);issues.extend(part['issues'])
            continue
        begin_issue=len(issues)
        raw=np.load(data_root/'radar_FFT'/('fft_'+fid+'.npy'),allow_pickle=False,mmap_mode='r')
        if raw.ndim!=3 or not np.iscomplexobj(raw):raise RuntimeError(f'Raw FFT not complex HWC: {fid}, {raw.shape}, {raw.dtype}')
        sample=ds[ds_i]
        x=np.asarray(sample['radar_fft']);truth=np.asarray(sample['free'])
        exp=np.concatenate([raw.real,raw.imag],axis=2).astype(np.float32)
        diff=float(np.max(np.abs(exp-x)))
        if diff>1e-6:issues.append(dict(frame_id=fid,issue=f'RADIalReady differs from raw real+imag by {diff} (normalization?)'))
        for issue in check_input_label_layout(raw.shape,x.shape,truth.shape,expected_label_shape):
            issues.append(dict(frame_id=fid,issue=issue))
        if not np.isfinite(x).all():issues.append(dict(frame_id=fid,issue='NaN/Inf radar'))
        if str(sample['seq'])!=r['sequence_id']:
            issues.append(dict(frame_id=fid,issue='RADIalReady label sequence mismatch'))
        masks_same=[]
        for directory in paths:
            pred=directory/(fid+'.npz')
            if r['split']!='test' or not pred.exists():continue
            with np.load(pred,allow_pickle=False) as z:
                if 'gt_occ' not in z.files:issues.append(dict(frame_id=fid,issue=f'{directory.parent.name}: gt_occ absent'))
                else:
                    same=np.array_equal(z['gt_occ'],(~truth).astype(np.float32))
                    if not same:issues.append(dict(frame_id=fid,issue=f'{directory.parent.name}: GT label disagrees with RADIalReady'))
                    masks_same.append(same)
                if 'sequence_id' not in z.files or str(z['sequence_id'].item())!=r['sequence_id']:
                    issues.append(dict(frame_id=fid,issue=f'{directory.parent.name}: prediction sequence disagreement'))
        sample_row={'frame_id':fid,'split':r['split'],'sequence_id':r['sequence_id'],
            'difficulty':r['difficulty'],'raw_fft_shape':str(tuple(raw.shape)),
            'raw_fft_dtype':str(raw.dtype),'complex_channels':int(raw.shape[-1]),
            'model_input_channels':int(x.shape[-1]),'model_input_shape':str(tuple(x.shape)),
            'expected_input_shape_from_raw':str((raw.shape[0],raw.shape[1],2*raw.shape[2])),
            'expected_label_shape_from_config':str(tuple(expected_label_shape)),
            'gt_mask_shape':str(tuple(truth.shape)),'gt_free_fraction':float(np.mean(truth)),
            'radar_min':float(np.min(x)),'radar_max':float(np.max(x)),
            'realimag_max_abs_error':diff,
            'all_seed_prediction_gt_matches_source':int(all(masks_same)) if masks_same else None}
        samples.append(sample_row)
        atomic_json(partfile,{'audit_version':VERSION,'source_hashes':current_hashes,
             'sample':sample_row,'issues':issues[begin_issue:]})
        if idx%50==0:print('Audited data sample',idx+1,'/',len(selected_rows),flush=True)
    channel_values={int(s['model_input_channels']) for s in samples}
    for model in model_contract:
        observed=model['model_profile_channels']
        if observed!='not_available' and int(observed) not in channel_values:
            issues.append(dict(frame_id='',issue=f"{model['seed']}: trained model channel count {observed} disagrees with radar channels {sorted(channel_values)}"))
    return samples,issues,model_contract,required_test

def main():
    a=parse();root=Path(a.data_root);cfg=cfgload(a.config)
    index=Path(a.sample_index)
    paths=sorted(Path(a.multi_seed_root).glob('seed_*/predictions'))
    if not paths:raise RuntimeError('Prediction directories not found')
    labels=root/'labels.csv'
    if not labels.is_file():raise FileNotFoundError(labels)
    ds=RADIalReady(str(root),difficult=True,statistics=None,load_camera=False)
    expected=source_split_rows(ds)
    observed=read_csv(index)
    expected_str=[{k:str(v) for k,v in r.items()} for r in expected]
    if observed!=expected_str:
        raise RuntimeError('Frozen source sample_index.csv differs from the current raw RADIal dataset')
    if len({r['sequence_id'] for r in expected if r['split']=='test'})<2:
        raise RuntimeError('Test split has fewer than two sequence clusters')
    out=Path(a.out_root)
    proto={'version':VERSION,'data_root':str(root.resolve()),'labels_sha':sha_file(labels),
          'index_sha':sha_file(index),'config_sha':sha_file(a.config),'sample_count':a.sample_count,
          'verify_checkpoints':a.verify_checkpoints,
          'seed_provenance_sha':{p.parent.name:sha_file(p/'_protocol.json') for p in paths},
          'code_sha':{f:sha_file(ROOT/f) for f in ('deepwave_revision.py',
            'radial_edge_nav/src/data/radial_ready_dataset.py','radial_edge_nav/src/data/splits.py',
            'scripts/r6_source_preprocessing_audit.py')}}
    with run_lock(out):
        ensure_protocol(out,proto)
        samples,issues,models,required_test=inventory(root,ds,expected,paths,a.sample_count,a.verify_checkpoints,out,
                         (int(cfg['data']['height']),int(cfg['data']['width'])))
        atomic_csv(out/'R6_sequence_manifest.csv',expected)
        atomic_csv(out/'R6_preprocessing_samples.csv',samples)
        atomic_csv(out/'R6_preprocessing_issues.csv',issues,fields=['frame_id','issue'])
        atomic_csv(out/'R6_model_channel_provenance.csv',models)
        counts=defaultdict(list)
        for r in expected:counts[(r['split'],r['sequence_id'])].append(r)
        atomic_csv(out/'R6_sequence_summary.csv',[{'split':s,'sequence_id':seq,'n_frames':len(group),
                  'n_easy':sum(r['difficulty']==0 for r in group),
                  'n_difficult':sum(r['difficulty']!=0 for r in group)}
                  for (s,seq),group in sorted(counts.items())])
        channels=sorted(set(int(s['model_input_channels']) for s in samples))
        contract={'status':'PASS' if not issues else 'FAIL','version':VERSION,
          'input_definition':'RADIal ready FFT complex HWC -> concatenate real,imag on last axis -> float32 -> CHW to UNetSmall',
          'normalization':'statistics=None; no channel-wise standardization and no log transform in the DeepWave source',
          'label_definition':'PNG FreeSpace ==255 after CenterCrop(512,448), Resize(256,224) NEAREST',
          'split_definition':'DeepWave source-defined named validation/test SEQUENCES; train is remaining sequences',
          'difficulty':'train/validation easy-only per configs/paper.yaml; test includes difficult',
          'input_channels_observed':channels,
          'radar_input_shape_policy':'H_raw x W_raw x (2*C_complex), without spatial resizing',
          'label_shape_expected':[int(cfg['data']['height']),int(cfg['data']['width'])],
          'sampled_n':len(samples),'total_index_n':len(expected),
          'test_n':len(required_test),'all_data_checked':len(samples)==len(expected),
          'n_issues':len(issues),'n_seeds':len(paths),
          'checkpoint_verification_requested':bool(a.verify_checkpoints),
          'checkpoint_verification_passed':bool(a.verify_checkpoints and all(
              m['checkpoint_sha256_verified']=='PASS' for m in models)),
          'unsupported_claims':['sensor polar orientation/geometric calibration not proven from FFT tensor alone',
              'FFT-RadNet released checkpoint split not established by this source audit',
              'absence of preprocessing mismatch for unaudited tensor files if sampling used']}
        atomic_json(out/'R6_preprocessing_contract.json',contract)
        atomic_json(out/'checkpoint_source_audit.json',{'completed':True,'status':contract['status'],
          'counts':{'indexed':len(expected),'audited':len(samples),'issues':len(issues)}})
        print('PREPROCESS AUDIT:',contract['status'],'indexed',len(expected),'audited',len(samples),'issues',len(issues))
        if issues:raise RuntimeError('Source audit failed; see R6_preprocessing_issues.csv')

if __name__=='__main__':main()
