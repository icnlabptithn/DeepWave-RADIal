#!/usr/bin/env python3
"""R7: paired length/availability/failure analysis on exactly the R6.2 records.

Never assigns zero/infinite path length to non-returned paths. The length
contrast is conditional on BOTH arms returning a route; report this selection.
Bootstrap samples test SEQUENCES, not 900 correlated episode-seed records.
"""
from __future__ import annotations
import argparse
import math
import sys
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radial_tiv.io import read_csv,atomic_csv,atomic_json,sha_file,ensure_protocol
from radial_tiv.benchmark import read_episodes
VERSION='r7_paired_lengths_1'
HEADS=(32,64); MAPS=('gt','pred'); COSTS=('uniform','pred_occ')

def f(row,key):
    v=row.get(key,'')
    return float(v) if v not in ('',None) else float('nan')

def group_stats(data):
    if not data:return dict(n=0,mean='',median='',q05='',q25='',q75='',q95='')
    x=np.asarray(data,dtype=float)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),q05=float(np.quantile(x,.05)),
                q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75)),q95=float(np.quantile(x,.95)))

def contrast_keys():
    a=[]
    for h in HEADS:
        for cost in COSTS:a.append(('map',('gt',cost,h),('pred',cost,h)))
    for maptype in MAPS:
        for cost in COSTS:a.append(('heading',(maptype,cost,32),(maptype,cost,64)))
    for maptype in MAPS:
        for h in HEADS:a.append(('cost',(maptype,'uniform',h),(maptype,'pred_occ',h)))
    return a

def analyze(rows,episodes,draws=2000,seed=72027):
    eps={x['episode_id']:x for x in episodes}
    keys={}; seqs=set(); seeds=set()
    for r in rows:
        k=(r['seed'],r['episode_id'],r['map_source'],r['cost_source'],int(r['heading_bins']))
        if k in keys:raise RuntimeError('Duplicate arm/seed/episode '+str(k))
        if r['episode_id'] not in eps or eps[r['episode_id']]['frame_id']!=r['frame_id']:raise RuntimeError('Episode mismatch')
        if r['sequence_id']!=eps[r['episode_id']]['sequence_id']:raise RuntimeError('Sequence mismatch')
        if int(r['returned']) not in (0,1):raise RuntimeError('Invalid returned')
        if int(r['returned'])==1 and not (math.isfinite(f(r,'path_length_m')) and f(r,'path_length_m')>=0):
            raise RuntimeError('Invalid returned-path length')
        if int(r['returned'])==0 and r['search_reason']=='success':raise RuntimeError('Failed search labelled success')
        keys[k]=r;seqs.add(r['sequence_id']);seeds.add(r['seed'])
    if len(eps)!=300 or len(seeds)!=3 or len(seqs)!=4 or len(keys)!=len(eps)*3*8:
        raise RuntimeError(f'Full R6.2 required: episodes={len(eps)}, seeds={len(seeds)}, sequences={len(seqs)}, rows={len(keys)}')
    for s in seeds:
        for ep in eps:
            for m in MAPS:
                for c in COSTS:
                    for h in HEADS:
                        if (s,ep,m,c,h) not in keys:raise RuntimeError('Missing factorial cell')
    baseline=[]; arm_rows=[]; causes=[]; paired=[]
    for (m,c,h) in [(m,c,h) for m in MAPS for c in COSTS for h in HEADS]:
        group=[r for k,r in keys.items() if k[2:]==(m,c,h)]
        returned=[r for r in group if int(r['returned'])]
        lengths=[f(r,'path_length_m') for r in returned]
        safe=[r for r in group if int(r['vehicle_safe_success'])]
        arm_rows.append(dict(map_source=m,cost_source=c,heading_bins=h,n=len(group),n_returned=len(returned),
               n_vehicle_completed=len(safe),returned_pct=100*len(returned)/len(group),
               completed_pct=100*len(safe)/len(group),search_ms_median=float(np.median([f(r,'search_ms') for r in group])),
               **{'length_'+k:v for k,v in group_stats(lengths).items()}))
        for reason,n in sorted(Counter(r['outcome'] for r in group).items()):
            causes.append(dict(map_source=m,cost_source=c,heading_bins=h,outcome=reason,count=n,rate_pct=100*n/len(group)))
        for r in group:
            ep=eps[r['episode_id']];direct=math.hypot(float(ep['goal_x_m'])-float(ep['start_x_m']),float(ep['goal_y_m'])-float(ep['start_y_m']))
            if direct<=0:raise RuntimeError('Invalid zero start/goal distance')
            baseline.append(dict(seed=r['seed'],episode_id=r['episode_id'],sequence_id=r['sequence_id'],
                  map_source=m,cost_source=c,heading_bins=h,returned=r['returned'],
                  vehicle_safe_success=r['vehicle_safe_success'],outcome=r['outcome'],
                  straight_distance_m=direct,path_length_m=f(r,'path_length_m') if int(r['returned']) else '',
                  path_length_over_direct_distance=f(r,'path_length_m')/direct if int(r['returned']) else ''))
    rng=np.random.default_rng(seed)
    seqnames=sorted(seqs)
    contrasts=[]
    for kind,arm0,arm1 in contrast_keys():
        sub=[]
        for s in sorted(seeds):
            for ep in eps:
                a=keys[(s,ep,*arm0)];b=keys[(s,ep,*arm1)]
                both=int(a['returned']) and int(b['returned'])
                dr=f(b,'path_length_m')-f(a,'path_length_m') if both else float('nan')
                rel=100*(f(b,'path_length_m')/f(a,'path_length_m')-1) if both and f(a,'path_length_m')>0 else float('nan')
                sub.append(dict(contrast=kind,arm_a='|'.join(map(str,arm0)),arm_b='|'.join(map(str,arm1)),
                    seed=s,episode_id=ep,sequence_id=a['sequence_id'],return_a=int(a['returned']),return_b=int(b['returned']),
                    completed_a=int(a['vehicle_safe_success']),completed_b=int(b['vehicle_safe_success']),
                    length_a_m=f(a,'path_length_m') if int(a['returned']) else '',length_b_m=f(b,'path_length_m') if int(b['returned']) else '',
                    paired_length_delta_m=dr if both else '',paired_length_pct=rel if math.isfinite(rel) else '',
                    outcome_a=a['outcome'],outcome_b=b['outcome']))
        paired+=sub
        both=[r for r in sub if r['return_a'] and r['return_b']]
        deltas=[float(r['paired_length_delta_m']) for r in both]
        comp_delta=np.array([r['completed_b']-r['completed_a'] for r in sub],float)
        seq2rows={ss:[i for i,r in enumerate(sub) if r['sequence_id']==ss] for ss in seqnames}
        ddraw=[];cdraw=[]
        for _ in range(draws):
            sample=rng.choice(seqnames,len(seqnames),replace=True)
            ix=[i for ss in sample for i in seq2rows[ss]]
            chunk=[sub[i] for i in ix]
            chosen=[float(r['paired_length_delta_m']) for r in chunk if r['return_a'] and r['return_b']]
            ddraw.append(float(np.mean(chosen)) if chosen else float('nan'))
            cdraw.append(float(np.mean([r['completed_b']-r['completed_a'] for r in chunk])*100))
        valid=np.asarray([x for x in ddraw if math.isfinite(x)],float)
        contrasts.append(dict(contrast=kind,arm_a='|'.join(map(str,arm0)),arm_b='|'.join(map(str,arm1)),n_pairs=len(sub),
              both_returned=len(both),a_only=sum(r['return_a'] and not r['return_b'] for r in sub),
              b_only=sum(r['return_b'] and not r['return_a'] for r in sub),
              neither=sum(not r['return_a'] and not r['return_b'] for r in sub),
              paired_length_mean_delta_m=float(np.mean(deltas)) if deltas else '',
              paired_length_ci95_low_m=float(np.quantile(valid,.025)) if len(valid) else '',
              paired_length_ci95_high_m=float(np.quantile(valid,.975)) if len(valid) else '',
              completion_delta_pp=float(comp_delta.mean()*100),completion_ci95_low_pp=float(np.quantile(cdraw,.025)),
              completion_ci95_high_pp=float(np.quantile(cdraw,.975)),n_sequences=len(seqnames),
              selection='Length change conditional on both arms returning; four-sequence cluster bootstrap; exploratory'))
    return baseline,arm_rows,causes,paired,contrasts

def make_figures(out,baseline,contrasts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Only paths returned, no imputed length for failures.
    fig,ax=plt.subplots(figsize=(6.3,3.3))
    for map_type,lab in [('gt','GT, uniform'),('pred','Predicted, uniform')]:
        x=[float(r['path_length_over_direct_distance']) for r in baseline if r['map_source']==map_type and r['cost_source']=='uniform' and int(r['heading_bins'])==32 and r['returned']=='1']
        ax.hist(x,bins=np.linspace(0.5,3.5,36),histtype='step',density=True,label=f'{lab}, n={len(x)}')
    ax.set(xlabel='Returned path length / initial start-goal distance',ylabel='Density',xlim=(.5,3.5))
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'R7_normalized_path_length_distribution.pdf');plt.close(fig)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--r6-2-results',required=True);p.add_argument('--primary-episodes',required=True);p.add_argument('--out-root',required=True)
    p.add_argument('--bootstrap-draws',type=int,default=2000);p.add_argument('--bootstrap-seed',type=int,default=72027)
    a=p.parse_args(argv);out=Path(a.out_root)
    if a.bootstrap_draws<200:raise ValueError('At least 200 bootstrap draws')
    src=Path(a.r6_2_results)/'R6_2_per_episode.csv'
    if not src.exists():raise FileNotFoundError(src)
    proto={'version':VERSION,'r6_2_csv_sha256':sha_file(src),'episodes_sha256':sha_file(a.primary_episodes),
           'bootstrap_draws':a.bootstrap_draws,'bootstrap_seed':a.bootstrap_seed,'code_sha256':sha_file(__file__)}
    ensure_protocol(out,proto)
    r=analyze(read_csv(src),read_episodes(a.primary_episodes),a.bootstrap_draws,a.bootstrap_seed)
    for fname,item in zip(('R7_path_length_per_episode.csv','R7_length_summary_by_arm.csv','R7_failure_outcomes.csv',
              'R7_paired_path_length.csv','R7_paired_length_and_completion_CI.csv'),r):atomic_csv(out/fname,item)
    make_figures(out,r[0],r[4]);atomic_json(out/'checkpoint_R7_01.json',{
      'status':'PASS','records':len(r[0]),'contrast_rows':len(r[4]),'four_sequences':True,
      'notes':'conditional length comparisons; four-sequence CIs exploratory'})
    print('R7 lengths complete,',len(r[0]),'rows; contrast table',len(r[4]))
if __name__=='__main__':main()
