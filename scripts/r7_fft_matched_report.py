#!/usr/bin/env python3
"""Analyze only GATED FFT-RadNet results produced by r6_fftradnet_gate.py.

Do not represent one FFT checkpoint repeated against three U-Net seeds as
three independent FFT training replicates. Label the asymmetry explicitly.
"""
from __future__ import annotations
import argparse,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radial_tiv.io import read_csv,atomic_csv,atomic_json,sha_file,ensure_protocol
VERSION='r7_fft_matched_report_1'

def evaluate_fft_gate(gate,checkpoint):
    if gate.get('status')!='PASS_DECLARED_AND_FILE_CHECKED':raise RuntimeError('FFT comparison BLOCKED: '+str(gate.get('reasons')))
    if not checkpoint.get('completed') or checkpoint.get('smoke_not_for_paper'):
        raise RuntimeError('FFT comparison BLOCKED: incomplete or smoke-mode evaluation')
    if not checkpoint.get('run_planner'):raise RuntimeError('Vehicle comparison unavailable: FFT planner not evaluated')
    if int(checkpoint.get('test_frames_evaluated',0))!=1035:
        raise RuntimeError('FFT comparison BLOCKED: require 1035 full test frames')

def summarize(rows,draws,seed):
    keys=set();seq=set();seeds=set()
    for r in rows:
        k=r['seed'],r['episode_id']
        if k in keys:raise RuntimeError('Duplicate FFT paired row '+str(k))
        keys.add(k);seeds.add(r['seed']);seq.add(r['sequence_id'])
    if len(keys)!=900 or len(seeds)!=3 or len(seq)!=4 or len({r['episode_id'] for r in rows})!=300:
        raise RuntimeError('Require 900 matched comparisons, 300 unique episodes, three U-Net seeds, four test sequences')
    fnames=('fft_vehicle_safe_success','unet_vehicle_safe_success','fft_planner_failed','unet_planner_failed',
            'fft_footprint_hit','unet_footprint_hit')
    for r in rows:
        if any(r[k] not in ('0','1') for k in fnames):raise RuntimeError('Invalid binary field')
    seqs=sorted(seq);seq_index={s:[i for i,r in enumerate(rows) if r['sequence_id']==s] for s in seqs}
    rng=np.random.default_rng(seed)
    out=[]
    for fftcol,unetcol,metric in [('fft_vehicle_safe_success','unet_vehicle_safe_success','vehicle_completion'),
      ('fft_planner_failed','unet_planner_failed','planner_failure'),
      ('fft_footprint_hit','unet_footprint_hit','sampled_footprint_hit')]:
        vals=np.array([int(r[fftcol])-int(r[unetcol]) for r in rows])
        bs=[]
        for _ in range(draws):
            index=[i for s in rng.choice(seqs,len(seqs),replace=True) for i in seq_index[s]]
            bs.append(100*float(np.mean(vals[index])))
        out.append(dict(metric=metric,fft_minus_unet_pp=100*float(np.mean(vals)),
            cluster_ci95_low_pp=float(np.quantile(bs,.025)),cluster_ci95_high_pp=float(np.quantile(bs,.975)),
            fft_mean_pct=100*float(np.mean([int(r[fftcol]) for r in rows])),
            unet_mean_pct=100*float(np.mean([int(r[unetcol]) for r in rows])),
            n_paired_records=len(rows),n_test_episodes=300,n_unet_training_seeds=3,n_fft_training_seeds=1,
            n_test_sequences=4,comparison='one independently trained FFT checkpoint vs three U-Net seeds; exploratory 4-cluster CI'))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fft-gate-results',required=True);p.add_argument('--out-root',required=True)
    p.add_argument('--bootstrap-draws',type=int,default=2000);p.add_argument('--bootstrap-seed',type=int,default=7377)
    a=p.parse_args();d=Path(a.fft_gate_results)
    gate=json.loads((d/'R6_fft_gate_status.json').read_text());ck=json.loads((d/'checkpoint_fft_gate.json').read_text())
    evaluate_fft_gate(gate,ck)
    infile=d/'R6_fft_vs_unet_vehicle_paired.csv'
    summary=summarize(read_csv(infile),a.bootstrap_draws,a.bootstrap_seed)
    meta={'version':VERSION,'fft_gate_status_sha':sha_file(d/'R6_fft_gate_status.json'),
        'fft_pair_csv_sha':sha_file(infile),'draws':a.bootstrap_draws,'bootstrap_seed':a.bootstrap_seed,'code_sha':sha_file(__file__)}
    out=Path(a.out_root);ensure_protocol(out,meta)
    atomic_csv(out/'R7_fft_matched_comparison.csv',summary)
    atomic_json(out/'checkpoint_R7_05.json',{'status':'PASS','n_metrics':len(summary),
       'caution':'File-level provenance cannot prove checkpoint training history; FFT model has one seed, U-Net has three; four test sequences'})
    print('Matched FFT reported from provenance-gated R6 source',len(summary),'metrics')
if __name__=='__main__':main()
