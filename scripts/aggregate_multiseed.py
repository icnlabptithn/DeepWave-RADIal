#!/usr/bin/env python3
"""Report mean +/- sample SD, never substitute seed variance for paired episode CI."""
import argparse,csv
from pathlib import Path
import numpy as np


def one(path):
    with open(path,encoding='utf8',newline='') as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-parent',required=True);p.add_argument('--out',default=None)
    a=p.parse_args();parent=Path(a.run_parent)
    folders=sorted(d for d in parent.glob('seed_*') if d.is_dir())
    if len(folders)<2:raise ValueError('Need >= 2 completed independent training seeds')
    samples=[]
    for folder in folders:
        paper=folder/'map_eval'/'table_I_new.csv'
        if not paper.exists():raise FileNotFoundError(paper)
        rows=one(paper)
        if len(rows)!=1:raise ValueError(paper)
        for metric in ('iou_free_full_macro','iou_free_0_50m_macro','f1_occupied_full_macro'):
            samples.append({'seed':folder.name,'family':'perception','metric':metric,'value':float(rows[0][metric])})
        plan=folder/'benchmark'/'gt'/'table_II_new.csv'
        if plan.exists():
            for row in one(plan):
                for metric in ('collision_all_pct','failure_pct','safe_success_pct'):
                    samples.append({'seed':folder.name,'family':'planning_'+row['policy'],
                                    'metric':metric,'value':float(row[metric])})
    # Incomplete planning runs must not be included in the same mean.
    grouped={}
    for item in samples:grouped.setdefault((item['family'],item['metric']),[]).append(item)
    results=[]
    for (family,metric),r in grouped.items():
        if len(r) not in (len(folders),0):raise RuntimeError(f'Partial seed results {family}/{metric}')
        z=np.array([v['value'] for v in r])
        results.append({'family':family,'metric':metric,'n_seeds':len(z),
          'mean':float(z.mean()),'sd_unbiased':float(z.std(ddof=1)),
          'min':float(z.min()),'max':float(z.max())})
    out=Path(a.out or parent/'seed_aggregate.csv');out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=['family','metric','n_seeds','mean','sd_unbiased','min','max'])
        w.writeheader();w.writerows(results)
    print(out)

if __name__=='__main__':main()
