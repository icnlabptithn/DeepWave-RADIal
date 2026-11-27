#!/usr/bin/env python3
"""Offline verification of R6.2 CSV deliverables (prediction cache not required)."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radial_tiv.io import read_csv, atomic_json, atomic_csv, sha_file

CSV_NEEDED=('R6_2_frozen_input_manifest.csv','R6_2_per_episode.csv',
            'R6_2_summary_by_seed.csv','R6_2_summary_by_sequence.csv',
            'R6_2_paired_per_episode.csv','R6_2_paired_by_seed.csv',
            'R6_2_paired_cluster_CI.csv','R6_2_failure_decomposition.csv','R6_2_failure_cases.csv','R6_2_validation.csv')


def validate(out,require_replay=False,allow_smoke=False):
    out=Path(out)
    required=tuple(out/p for p in CSV_NEEDED)+tuple(out/f'checkpoint_{i:02d}.json' for i in (1,2,3))+(out/'_protocol.json',)
    for p in required:
        if not p.is_file():raise FileNotFoundError(p)
    checkpoints=[json.loads((out/f'checkpoint_{i:02d}.json').read_text(encoding='utf8')) for i in (1,2,3)]
    protocol=json.loads((out/'_protocol.json').read_text(encoding='utf8'))
    if not all(p['complete'] for p in checkpoints):raise RuntimeError('Not all checkpoints are complete')
    n=int(protocol['n_episodes']);smoke=bool(protocol.get('smoke_only'))
    if smoke and not allow_smoke:raise RuntimeError('Refusing nonpublishable --limit smoke output; pass --allow-smoke for tests only')
    if not smoke and n!=300:raise RuntimeError('Full experimental manifest MUST contain 300 episodes')
    if require_replay and any(checkpoints[1].get(k)!='verified' for k in (
       'original_R5_32_heading_predicted_replay','original_R6_32_heading_replay')):
        raise RuntimeError('Original R5/R6 baseline replay status not verified')
    exp=n*3*8;expected_pairs=n*3*12
    rows=read_csv(out/'R6_2_per_episode.csv')
    pairs=read_csv(out/'R6_2_paired_per_episode.csv')
    if len(read_csv(out/'R6_2_failure_decomposition.csv'))!=36:raise RuntimeError('Missing per-seed decomposition rows')
    if len(rows)!=exp or len(pairs)!=expected_pairs:
        raise RuntimeError(f'Wrong row counts: experimental={len(rows)}/{exp}, paired={len(pairs)}/{expected_pairs}')
    keys={(r['seed'],r['episode_id'],r['heading_bins'],r['map_source'],r['cost_source']) for r in rows}
    pkeys={(r['seed'],r['episode_id'],r['comparison_factor'],r['held_fixed_1'],r['held_fixed_2']) for r in pairs}
    if len(keys)!=exp or len(pkeys)!=expected_pairs:raise RuntimeError('Duplicate factorial or paired keys')
    if {r['heading_bins'] for r in rows}!={'32','64'} or {r['map_source'] for r in rows}!={'gt','pred'} or {r['cost_source'] for r in rows}!={'uniform','pred_occ'}:
        raise RuntimeError('Missing factorial arms')
    if {r['seed'] for r in rows}!={'seed_0000','seed_0001','seed_0002'}:raise RuntimeError('Missing training seed')
    manifests=read_csv(out/'R6_2_frozen_input_manifest.csv')
    if len(manifests)!=n:raise RuntimeError('Frozen input manifest wrong length')
    for r in read_csv(out/'R6_2_validation.csv'):
        if str(r['pass'])!='1':raise RuntimeError('Previously recorded validation failure: '+r['check'])
    gtu={}
    for r in rows:
        if r['map_source']=='gt' and r['cost_source']=='uniform':
            k=r['episode_id'],r['heading_bins']
            val=r['returned'],r['vehicle_safe_success'],r['search_expansions'],r['search_reason']
            if k in gtu and gtu[k]!=val:raise RuntimeError('GT-uniform varies between seed repeated rows')
            gtu[k]=val
    if len(gtu)!=2*n:raise RuntimeError('GT-uniform incomplete')
    files=[]
    for p in required:
        files.append({'file':p.name,'sha256':sha_file(p),'size_bytes':p.stat().st_size})
    atomic_csv(out/'R6_2_output_manifest.csv',files)
    rec={'status':'PASS','n_episodes':n,'n_seed':3,'factorial_rows':len(rows),
         'paired_rows':len(pairs),'smoke_only':smoke,'original_replay_R5':checkpoints[1].get('original_R5_32_heading_predicted_replay'),
         'original_replay_R6':checkpoints[1].get('original_R6_32_heading_replay'),
         'sha256_manifest':'R6_2_output_manifest.csv',
         'limitation':'Four test sequences; finite search, paired bootstrap by sequence, post-hoc heading sensitivity'}
    atomic_json(out/'R6_2_validation_receipt.json',rec)
    return rec


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-root',required=True)
    p.add_argument('--require-replay',action='store_true')
    p.add_argument('--allow-smoke',action='store_true')
    a=p.parse_args(argv)
    print(json.dumps(validate(a.out_root,a.require_replay,a.allow_smoke),indent=2))

if __name__=='__main__':main()
