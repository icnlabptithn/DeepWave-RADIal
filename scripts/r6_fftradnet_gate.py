#!/usr/bin/env python3
"""STRICT FFT-RadNet comparison gate: no matched-evaluation claim without evidence.

Inputs: verified FFT probability exports, checkpoint/config/repo provenance,
actual training/validation sample ID manifests, original DeepWave sample_index,
and a PASS R6 preprocessing audit. BLOCKED exports NO comparison table.

This checks reproducible file evidence; it cannot recover a missing training
history from a released neural-network checkpoint.
"""
from __future__ import annotations
import argparse
import json
import sys
import hashlib
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepwave_revision import cfgload,run_lock
from radial_tiv.io import atomic_csv,atomic_json,atomic_npz,read_csv,sha_file,ensure_protocol
from radial_tiv.benchmark import read_episodes,load_maps
from radial_edge_nav.src.utils.metrics import compute_metrics_free_occ
from radial_tiv.revision import geometry_from
from radial_tiv.r5_lattice import LatticeSettings
from scripts.r5_vehicle_aware_benchmark import run_condition

ROOT=Path(__file__).resolve().parents[1]
VERSION='r6_fft_gate_1'

def parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--fft-export',required=True,help='Directory p_free_000001.npy files OR 000001.npz')
    p.add_argument('--fft-provenance',required=True,help='Filled explicit provenance JSON; template in examples')
    p.add_argument('--sample-index',required=True,help='Source audit canonical R6_sequence_manifest.csv')
    p.add_argument('--source-audit-dir',required=True,help='Must contain PASS R6_preprocessing_contract.json')
    p.add_argument('--multi-seed-root',required=True)
    p.add_argument('--out-root',required=True)
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--r5-settings',default='configs/r5_vehicle.json')
    p.add_argument('--primary-episodes',default=None)
    p.add_argument('--r5-results',default=None)
    p.add_argument('--run-planner',action='store_true',help='After fully passing gate, run identical R5 pointwise vehicle lattice')
    p.add_argument('--limit',type=int,default=None,help='SMOKE ONLY, no publishable comparison')
    return p.parse_args()

def normal_id(value):
    s=str(value).strip()
    if s.endswith('.0') and s[:-2].isdigit():s=s[:-2]
    if not s.isdigit():raise ValueError('Non-numeric frame/sample ID: '+repr(value))
    return s.zfill(6)

def ids_from_manifest(path):
    p=Path(path)
    if not p.exists():raise FileNotFoundError(p)
    if p.suffix.lower()=='.csv':
        rows=read_csv(p)
        if not rows:raise RuntimeError('Empty split file '+str(p))
        keys=[k for k in ('frame_id','sample_id') if k in rows[0]]
        if not keys:raise RuntimeError(f'{p}: missing frame_id/sample_id column')
        values=[normal_id(r[keys[0]]) for r in rows]
    else:values=[normal_id(line) for line in p.read_text().splitlines() if line.strip()]
    if len(values)!=len(set(values)):raise RuntimeError('Duplicate sample ID in '+str(p))
    return set(values)

def source_file_map(folder):
    directory=Path(folder)
    if (directory/'p_free').is_dir():directory=directory/'p_free'
    result={}
    for p in sorted(directory.iterdir()):
        if p.suffix not in ('.npy','.npz'):continue
        stem=p.stem.replace('p_free_','')
        if not stem.isdigit():continue
        fid=normal_id(stem)
        if fid in result:raise RuntimeError('Duplicate FFT output frame ID: '+fid)
        result[fid]=p
    return result

def load_fft(path):
    if path.suffix=='.npy':x=np.load(path,allow_pickle=False)
    else:
        with np.load(path,allow_pickle=False) as src:
            if 'p_free' in src.files:x=src['p_free']
            elif 'p_occ' in src.files:x=1-src['p_occ']
            else:raise RuntimeError('FFT source NPZ has no p_free/p_occ: '+str(path))
    x=np.asarray(x,dtype=np.float32).squeeze()
    if x.shape!=(256,224) or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError(f'FFT map invalid: {path}: {x.shape}')
    return x

def provenance_checks(args,index):
    reasons=[]
    try:prov=json.loads(Path(args.fft_provenance).read_text(encoding='utf8'))
    except (OSError,ValueError) as exc:return None,[f'cannot read provenance JSON: {exc}']
    required=['repository_commit','checkpoint_path','config_path','train_ids_path',
              'val_ids_path','output_semantics','input_preprocessing_description',
              'label_transform_description','checkpoint_training_evidence']
    for k in required:
        if not prov.get(k):reasons.append('missing provenance field '+k)
    if str(prov.get('output_semantics',''))!='sigmoid_free_probability':
        reasons.append('output_semantics must be sigmoid_free_probability')
    if not re.fullmatch(r'[0-9a-fA-F]{7,40}',str(prov.get('repository_commit',''))):
        reasons.append('repository_commit must be a concrete 7–40 digit hexadecimal git commit')
    for name in ('checkpoint_path','config_path','train_ids_path','val_ids_path','checkpoint_training_evidence'):
        p=Path(prov.get(name,''))
        if not p.is_file():reasons.append(f'file unavailable: {name}={p}')
    if reasons:return prov,reasons
    # File-level proof of source and declared training/eval split, not an
    # inference about history of weights. Any conflict => no comparison.
    try:
        tr=ids_from_manifest(prov['train_ids_path'])
        val=ids_from_manifest(prov['val_ids_path'])
    except (ValueError,RuntimeError,OSError) as exc:return prov,[str(exc)]
    exptr={r['frame_id'] for r in index if r['split']=='train' and int(r['difficulty'])==0}
    expval={r['frame_id'] for r in index if r['split']=='val' and int(r['difficulty'])==0}
    if tr!=exptr:reasons.append(f'FFT training manifest != DeepWave easy-only train: FFT={len(tr)} vs U-Net={len(exptr)}, symmetric_diff={len(tr^exptr)}')
    if val!=expval:reasons.append(f'FFT validation manifest != DeepWave easy-only validation: FFT={len(val)} vs U-Net={len(expval)}, symmetric_diff={len(val^expval)}')
    if tr&val:reasons.append('FFT train and val frame IDs overlap')
    try:
        claim=json.loads(Path(prov['checkpoint_training_evidence']).read_text(encoding='utf8'))
        for k,expected in [('checkpoint_sha256',sha_file(prov['checkpoint_path'])),
                           ('config_sha256',sha_file(prov['config_path'])),
                           ('train_manifest_sha256',sha_file(prov['train_ids_path'])),
                           ('val_manifest_sha256',sha_file(prov['val_ids_path']))]:
            if claim.get(k)!=expected:reasons.append(f'checkpoint training evidence hash differs for {k}')
    except (ValueError,OSError) as exc:reasons.append('cannot validate training evidence JSON: '+str(exc))
    return prov,reasons

def map_metrics(p_free,gt_occ):
    gt_free=1-np.asarray(gt_occ,dtype=np.float32)
    full=compute_metrics_free_occ(p_free,gt_free,thr=.5)
    near=compute_metrics_free_occ(p_free[:124],gt_free[:124],thr=.5)
    return {'iou_free':full['iou_free'],'iou_near_0_50m':near['iou_free'],
            'f1_occ':full['f1_occ'],'occupied_recall':full['recall_occ']}

def main():
    a=parse();cfg=cfgload(a.config)
    manifest=read_csv(a.sample_index)
    if not manifest:raise RuntimeError('Empty source index')
    ids_test={r['frame_id'] for r in manifest if r['split']=='test'}
    if not ids_test:raise RuntimeError('Empty test frame set')
    audit_path=Path(a.source_audit_dir)/'R6_preprocessing_contract.json'
    if not audit_path.exists():raise FileNotFoundError('First run R6 source audit: '+str(audit_path))
    audit=json.loads(audit_path.read_text(encoding='utf8'))
    reasons=[]
    if audit.get('status')!='PASS':reasons.append('source preprocessing audit did not PASS')
    if not audit.get('all_data_checked'):
        reasons.append('FFT matched comparison requires --sample-count 0 (all indexed source frames), not sampled data audit')
    if int(audit.get('test_n',-1))!=len(ids_test):reasons.append('source audit/test manifest count mismatch')
    paths=sorted(Path(a.multi_seed_root).glob('seed_*/predictions'))
    if not paths:reasons.append('no U-Net predictions directories')
    fftfiles=source_file_map(a.fft_export)
    if set(fftfiles)!=ids_test:
        reasons.append(f'FFT test inventory mismatch: missing={len(ids_test-set(fftfiles))}, extra={len(set(fftfiles)-ids_test)}')
    prov,more=provenance_checks(a,manifest);reasons+=more
    if a.run_planner and not (a.primary_episodes and a.r5_results):
        reasons.append('--run-planner requires --primary-episodes and --r5-results')
    if a.limit is not None and a.limit<1:raise ValueError('limit must be positive')
    out=Path(a.out_root);out.mkdir(parents=True,exist_ok=True)
    gate={'status':'BLOCKED' if reasons else 'PASS_DECLARED_AND_FILE_CHECKED',
          'reasons':reasons,'scope':'test-matched and training-manifest-verified; network tasks/architecture still differ',
          'caution':'Checkpoint training history is supported by supplied evidence; not independently reconstructed from weights',
          'fft_test_frames':len(fftfiles),'unet_test_frames':len(ids_test)}
    atomic_json(out/'R6_fft_gate_status.json',gate)
    atomic_csv(out/'R6_fft_gate_issues.csv',[{'issue':r} for r in reasons],fields=['issue'])
    if reasons:
        print('FFT GATE BLOCKED:',*reasons,sep='\n - ',flush=True)
        return 2
    meta={'version':VERSION,'source_audit_sha':sha_file(audit_path),
          'index_sha':sha_file(a.sample_index),'settings_sha':sha_file(a.r5_settings),
          'fft_provenance_sha':sha_file(a.fft_provenance),
          'fft_training_evidence_sha':sha_file(prov['checkpoint_training_evidence']),
          'fft_checkpoint_sha':sha_file(prov['checkpoint_path']),
          'fft_config_sha':sha_file(prov['config_path']),
          'fft_source_manifest_sha':hashlib.sha256('\n'.join(sorted(str(fftfiles[f].resolve())+' '+sha_file(fftfiles[f]) for f in fftfiles)).encode()).hexdigest(),
          'unet_protocols':{p.parent.name:sha_file(p/'_protocol.json') for p in paths},
          'source_code_sha':sha_file(__file__),
          'r5_code_sha':sha_file(ROOT/'radial_tiv/r5_lattice.py'),
          'limit':a.limit,'planner':a.run_planner,
          'r5_results_sha':sha_file(Path(a.r5_results)/'R5_per_episode_all.csv') if a.r5_results else None,
          'episode_sha':sha_file(a.primary_episodes) if a.primary_episodes else None}
    with run_lock(out):
        # The gate file is intentionally allowed before the protocol on first pass.
        if not (out/'_protocol.json').exists():
            (out/'R6_fft_gate_status.json').unlink(missing_ok=True)
            (out/'R6_fft_gate_issues.csv').unlink(missing_ok=True)
        ensure_protocol(out,meta)
        atomic_json(out/'R6_fft_gate_status.json',gate)
        rows=[];fft_out=out/'fft_predictions';fft_out.mkdir(parents=True,exist_ok=True)
        parts=out/'fft_map_parts';parts.mkdir(parents=True,exist_ok=True)
        selected_ids=sorted(ids_test)[:a.limit] if a.limit else sorted(ids_test)
        lookup={r['frame_id']:r for r in manifest}
        for j,fid in enumerate(selected_ids):
            part=parts/(fid+'.csv');cached=fft_out/(fid+'.npz')
            if part.exists() and cached.exists():
                oldrows=read_csv(part)
                if len(oldrows)!=len(paths)+1 or {r['frame_id'] for r in oldrows}!={fid}:
                    raise RuntimeError('Corrupt FFT audit partial record: '+str(part))
                rows.extend(oldrows)
                continue
            pfree=load_fft(fftfiles[fid]);gt=None
            begin=len(rows)
            for pd in paths:
                pp,gg,_=load_maps(pd/(fid+'.npz'))
                if gt is None:gt=gg
                elif not np.array_equal(gt,gg):raise RuntimeError('GT source varies by seed for FFT frame '+fid)
                met=map_metrics(1-pp,gt)
                rows.append(dict(frame_id=fid,sequence_id=lookup[fid]['sequence_id'],
                  seed=pd.parent.name,model='DeepWave_UNetSmall',**met))
            rows.append(dict(frame_id=fid,sequence_id=lookup[fid]['sequence_id'],
                 seed='FFT_single_checkpoint',model='FFTRadNet',**map_metrics(pfree,gt)))
            output=fft_out/(fid+'.npz')
            if not output.exists():atomic_npz(output,p_occ=1-pfree,gt_occ=gt,
              sequence_id=np.array(lookup[fid]['sequence_id']))
            else:
                with np.load(output,allow_pickle=False) as old:
                    if not np.array_equal(old['p_occ'],1-pfree) or not np.array_equal(old['gt_occ'],gt):
                        raise RuntimeError('Stale FFT processed cache: '+str(output))
            atomic_csv(part,rows[begin:])
            if (j+1)%100==0:print('FFT evaluation',j+1,'/',len(selected_ids),flush=True)
        atomic_csv(out/'R6_fft_map_per_frame.csv',rows)
        aggregated=[];grouped=defaultdict(list)
        for r in rows:grouped[(r['model'],r['seed'])].append(r)
        for (model,seed),group in sorted(grouped.items()):
            aggregated.append({'model':model,'seed':seed,'n':len(group),
               **{metric+'_mean':float(np.mean([float(x[metric]) for x in group]))
                  for metric in ('iou_free','iou_near_0_50m','f1_occ','occupied_recall')},
               'validation_condition':'same sample IDs, source masks, 0.5 threshold; checkpoint train/val IDs declared matched'})
        atomic_csv(out/'R6_fft_map_summary.csv',aggregated)
        if a.run_planner:
            eps=read_episodes(a.primary_episodes)
            if a.limit is None and len(eps)!=300:raise RuntimeError('Planner needs 300 frozen episodes')
            if a.limit:eps=eps[:a.limit]
            r5root=Path(a.r5_results)
            r5meta=json.loads((r5root/'_protocol.json').read_text(encoding='utf8'))
            if r5meta.get('r3_episode_sha')!=sha_file(a.primary_episodes) or r5meta.get('r5_settings_sha')!=sha_file(a.r5_settings):
                raise RuntimeError('R5 baseline run protocol differs from FFT lattice run')
            settings=json.loads(Path(a.r5_settings).read_text(encoding='utf8'))
            cond=next(m for m in settings['methods'] if m['id']=='bilinear_occ_vehicle')
            car=settings['car'];geom=geometry_from(cfg);conf=LatticeSettings(**settings['lattice'])
            parts=out/'FFT_vehicle_parts';parts.mkdir(exist_ok=True)
            for e in eps:
                f=parts/(e['episode_id']+'.csv')
                if f.exists():
                    if len(read_csv(f))!=1:raise RuntimeError('Invalid FFT planner part '+str(f))
                    continue
                if e['frame_id'] not in selected_ids:raise RuntimeError('FFT run missing frame '+e['frame_id'])
                pred,gt,_=load_maps(fft_out/(e['frame_id']+'.npz'))
                result,_,_=run_condition(e,gt,pred,geom,car,settings,cond,conf,trace=False)
                atomic_csv(f,[result])
            fft_rows=[read_csv(parts/(e['episode_id']+'.csv'))[0] for e in eps]
            atomic_csv(out/'R6_fft_vehicle_per_episode.csv',fft_rows)
            r5_rows=[r for r in read_csv(r5root/'R5_per_episode_all.csv')
                    if r['scenario']=='primary' and r['method']=='bilinear_occ_vehicle']
            r5key={(r['seed'],r['episode_id']):r for r in r5_rows}
            paired=[]
            for seed in [p.parent.name for p in paths]:
                for e,fr in zip(eps,fft_rows):
                    old=r5key.get((seed,e['episode_id']))
                    if old is None:raise RuntimeError('R5 row missing for matched FFT comparator')
                    if old['frame_id']!=e['frame_id']:raise RuntimeError('R5 frame differs from FFT')
                    paired.append({'seed':seed,'episode_id':e['episode_id'],'sequence_id':e['sequence_id'],
                         'fft_vehicle_safe_success':fr['vehicle_safe_success'],
                         'unet_vehicle_safe_success':old['vehicle_safe_success'],
                         'fft_planner_failed':fr['planner_failed'],
                         'unet_planner_failed':old['planner_failed'],
                         'fft_footprint_hit':fr['reference_sampled_footprint_collision'],
                         'unet_footprint_hit':old['reference_sampled_footprint_collision']})
            atomic_csv(out/'R6_fft_vs_unet_vehicle_paired.csv',paired)
        atomic_json(out/'checkpoint_fft_gate.json',{'completed':True,
             'status':gate['status'],'test_frames_evaluated':len(selected_ids),
             'run_planner':a.run_planner,'smoke_not_for_paper':bool(a.limit)})
        print('FFT GATE PASSED; matched evaluation outputs ready',flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
