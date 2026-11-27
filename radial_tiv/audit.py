"""Independent consistency checks for exported planning tables (not an accuracy guarantee)."""
from pathlib import Path
from .io import read_csv,atomic_csv,atomic_json


def audit(run_root):
    root=Path(run_root)
    primary='fixed' if (root/'benchmark'/'fixed'/'summary.csv').exists() else 'gt'
    mandatory=[root/'checkpoints'/'best.pt',root/'episodes.csv',root/'predictions'/'_protocol.json',
               root/'benchmark'/primary/'summary.csv',root/'benchmark'/primary/'per_episode.csv',
               root/'benchmark'/'pred'/'summary.csv',root/'map_eval'/'map_summary.csv']
    findings=[]
    def emit(code,status,detail):findings.append({'check':code,'status':status,'detail':detail})
    missing=[str(p) for p in mandatory if not p.exists()]
    if missing:
        emit('required_outputs','FAIL','Missing: '+str(missing))
        atomic_csv(root/'audit_findings.csv',findings);return findings
    emit('required_outputs','PASS',f'{len(mandatory)} mandatory outputs exist')
    episodes=read_csv(root/'episodes.csv');keys={e['episode_id'] for e in episodes}
    emit('unique_episodes','PASS' if len(keys)==len(episodes) else 'FAIL',f'{len(keys)} unique / {len(episodes)} records')
    rows=read_csv(root/'benchmark'/primary/'per_episode.csv')
    main=[r for r in rows if r['suite']=='main']
    policies=sorted(set(r['policy'] for r in main))
    perpol={p:[r for r in main if r['policy']==p] for p in policies}
    n=len(episodes)
    for pol,rr in perpol.items():
        status='PASS' if len(rr)==n and {r['episode_id'] for r in rr}==keys else 'FAIL'
        emit('paired_episode_'+pol,status,f'{len(rr)}/{n} rows for {pol}')
    prediction_policies=[p for p in policies if p!='gt_astar']
    counts={p:sum(int(r['failed']) for r in perpol[p]) for p in prediction_policies}
    emit('same_feasible_set','PASS' if len(set(counts.values()))<=1 else 'FAIL',str(counts))
    for pol,rr in perpol.items():
        coll=sum(int(r['collision']) for r in rr);fail=sum(int(r['failed']) for r in rr)
        safe=sum(int(r['safe_success']) for r in rr)
        correct=coll+fail+safe==n and all(int(r['collision'])+int(r['failed'])+int(r['safe_success'])==1 for r in rr)
        emit('outcome_partition_'+pol,'PASS' if correct else 'FAIL',f'{pol}: collision={coll} fail={fail} safe={safe} N={n}')
    speeds={float(r['speed_mps']) for r in main if r['policy']=='speed' and r['speed_mps'] not in ('',None)}
    emit('speed_variation','WARNING' if len(speeds)<=1 else 'PASS',
         f'{len(speeds)} distinct recorded/assumed speed values in main benchmark; no physical vehicle-dynamics test')
    optional=[('calibration_metrics',root/'calibration'/'calibration_summary.csv'),
        ('inflation_clearance_controls',root/'benchmark'/primary/'inflation_clearance_ablation.csv'),
        ('vehicle_feasibility',root/'vehicle'/'gt'/'vehicle_summary.csv'),
        ('temporal_registered_replay',root/'temporal'/'temporal_summary.csv'),
        ('fft_radnet_control',root/'fft_benchmark'/'gt'/'table_II_new.csv'),
        ('model_complexity',root/'model_profile.json'),
        ('qualitative_axes',root/'figures'/'fig_qualitative.pdf')]
    for name,path in optional:
        emit(name,'PASS' if path.exists() else 'WARNING',
             f'{path}: present' if path.exists() else f'{path}: additional reviewer evidence not run')
    emit('multi_seed_variance','WARNING','Run at least 3 independent training seeds; this one-run audit cannot establish seed variance')
    emit('raw_data_alignment','MANUAL','Confirm visual correspondence of radar range/azimuth axes and free-space masks before publication')
    status='FAIL' if any(r['status']=='FAIL' for r in findings) else 'PASS_WITH_WARNINGS'
    atomic_csv(root/'audit_findings.csv',findings)
    atomic_json(root/'audit_report.json',{'overall':status,'n_episodes':n,'main_policies':policies,'findings':findings})
    return findings
