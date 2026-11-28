#!/usr/bin/env python3
"""Generate exact easy-only FFT train/val IDs and full test IDs from audited RADIal.

This does NOT train FFT-RadNet or claim checkpoint provenance. Use exported IDs
inside the external trainer; save actual training log/commit/checkpoint hashes.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radial_tiv.io import read_csv,atomic_csv,atomic_json,sha_file,ensure_protocol
VERSION='r7_fft_splits_1'

def export_ids(rows):
    if not rows:raise ValueError('No source audit manifest')
    expected={'train':6118,'val':786,'test':1035}
    out={}
    for split in ('train','val','test'):
        filt=[r for r in rows if r['split']==split and (split=='test' or int(r['difficulty'])==0)]
        ids=[r['frame_id'] for r in filt]
        if len(ids)!=len(set(ids)) or len(ids)!=expected[split]:
            raise RuntimeError(f'{split}: unexpected IDs {len(ids)} / {expected[split]} or duplicates')
        out[split]=sorted(ids)
    if (set(out['train'])&set(out['val']) or set(out['train'])&set(out['test']) or set(out['val'])&set(out['test'])):
        raise RuntimeError('Overlapping samples across splits')
    return out

def get_matching_subset(external_fft_dataset,frame_ids):
    """Return indices for an external FFT-RadNet dataset.sample_keys listing.

    Feed these into torch.utils.data.Subset(dataset, indices). External
    trainer must actually use these subsets and record the IDs it consumed.
    """
    names=getattr(external_fft_dataset,'sample_keys',None)
    if names is None:raise RuntimeError('External FFTRadNet dataset lacks sample_keys; inspect its version')
    lookup={int(s):i for i,s in enumerate(names)}
    if len(lookup)!=len(names):raise RuntimeError('External dataset duplicates sample_keys')
    missing=[fid for fid in frame_ids if int(fid) not in lookup]
    if missing:raise RuntimeError('External FFT dataset missing audited IDs: '+str(missing[:8]))
    return [lookup[int(fid)] for fid in frame_ids]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-audit-dir',required=True);p.add_argument('--out-root',required=True)
    a=p.parse_args();src=Path(a.source_audit_dir);audit=src/'R6_preprocessing_contract.json';idx=src/'R6_sequence_manifest.csv'
    info=json.loads(audit.read_text(encoding='utf8'))
    if info.get('status')!='PASS' or not info.get('all_data_checked'):
        raise RuntimeError('Only full C04-v2 PASS audit is valid')
    ids=export_ids(read_csv(idx));out=Path(a.out_root)
    pr={'version':VERSION,'audit_sha':sha_file(audit),'manifest_sha':sha_file(idx),'code_sha':sha_file(__file__)}
    ensure_protocol(out,pr)
    for split,frame_ids in ids.items():
        atomic_csv(out/f'FFT_{split}_frame_ids.csv',[{'frame_id':s} for s in frame_ids])
    atomic_json(out/'checkpoint_R7_00_fft_splits.json',{'status':'PASS',
         'n_train_easy':len(ids['train']),'n_val_easy':len(ids['val']),'n_test_full':len(ids['test']),
         'note':'Train/val list export does NOT establish that an existing FFT checkpoint was trained on it'})
    print('FFT-RadNet candidate matched frame-ID manifests exported; no training executed')
if __name__=='__main__':main()
