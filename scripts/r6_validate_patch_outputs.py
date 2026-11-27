#!/usr/bin/env python3
"""Validate R6.1 C04-v2, D01 and D02 CSV/checkpoint completeness.

This is an INTERNAL CONSISTENCY check of output artifacts, not a substitute
for scientific replication from the original RADIal data and checkpoints.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radial_tiv.io import read_csv,atomic_json


def inspect(a):
    checks=[]
    def test(name,ok,detail=''):
        checks.append({'check':name,'pass':bool(ok),'detail':str(detail)})
    if a.audit_dir:
        base=Path(a.audit_dir)
        c=json.loads((base/'R6_preprocessing_contract.json').read_text(encoding='utf8'))
        t=json.loads((base/'checkpoint_source_audit.json').read_text(encoding='utf8'))
        issues=read_csv(base/'R6_preprocessing_issues.csv')
        rows=read_csv(base/'R6_preprocessing_samples.csv')
        models=read_csv(base/'R6_model_channel_provenance.csv')
        test('C04-version',c.get('version')=='r6_source_preprocessing_2',c.get('version'))
        test('C04-PASS',c.get('status')=='PASS' and t.get('completed'),c.get('status'))
        test('C04-zero-issues',len(issues)==0 and c.get('n_issues')==0,len(issues))
        test('C04-audited-count',len(rows)==c.get('sampled_n')==t.get('counts',{}).get('audited'),len(rows))
        test('C04-full-scan',not a.require_full or
             (c.get('all_data_checked') and len(rows)==c.get('total_index_n')),c.get('all_data_checked'))
        test('C04-model-seeds',len(models)==a.expect_seeds,len(models))
        test('C04-checkpoint-verified',not a.require_checkpoints or
             (c.get('checkpoint_verification_passed') and
              all(r['checkpoint_sha256_verified']=='PASS' for r in models)),
             c.get('checkpoint_verification_passed'))
    if a.diagnostic_root:
        base=Path(a.diagnostic_root)
        triage=base/'triage'; rerun=base/'rerun'
        rows=read_csv(triage/'R6_GT_failure_triage.csv')
        detail=read_csv(triage/'R6_GT_failure_counterexamples.csv')
        checkpoint=json.loads((triage/'checkpoint_triage.json').read_text(encoding='utf8'))
        n=len(rows)
        test('D01-complete',checkpoint.get('complete') and checkpoint.get('n_gt_failure')==n,n)
        test('D01-no-duplicates',len({r['episode_id'] for r in rows})==n,n)
        test('D01-expect-failure-count',a.expect_gt_failures is None or n==a.expect_gt_failures,n)
        test('D01-three-seed-pairs',len(detail)==n*a.expect_seeds,len(detail))
        if a.require_rerun or (rerun/'checkpoint_failure_diagnostic.json').exists():
            cp=json.loads((rerun/'checkpoint_failure_diagnostic.json').read_text(encoding='utf8'))
            rr=read_csv(rerun/'R6_GT_failure_lattice_sensitivity.csv')
            expected=n*(5+a.expect_seeds)
            keys=[(r['episode_id'],r['variant'],r['seed']) for r in rr]
            test('D02-complete',cp.get('complete') and cp.get('n_completed')==len(rr),len(rr))
            test('D02-full-count',not a.require_rerun or
                (len(rr)==expected and not cp.get('smoke_only')),f'{len(rr)} expected {expected}')
            test('D02-no-duplicates',len(set(keys))==len(rr),len(rr))
            test('D02-exact-replay-count',sum(r['variant']=='exact_replay' for r in rr)==cp.get('n_gt_failed_rechecked'),
                 cp.get('n_gt_failed_rechecked'))
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-dir')
    p.add_argument('--diagnostic-root')
    p.add_argument('--require-full',action='store_true')
    p.add_argument('--require-checkpoints',action='store_true')
    p.add_argument('--require-rerun',action='store_true')
    p.add_argument('--expect-seeds',type=int,default=3)
    p.add_argument('--expect-gt-failures',type=int,default=18)
    p.add_argument('--report',required=True)
    a=p.parse_args()
    if not a.audit_dir and not a.diagnostic_root:p.error('At least one output directory required')
    checks=inspect(a)
    status='PASS' if all(c['pass'] for c in checks) else 'FAIL'
    atomic_json(a.report,{'status':status,'checks':checks,
       'interpretation':'Output completeness only, not independent scientific replication'})
    for c in checks:print(('PASS' if c['pass'] else 'FAIL'),c['check'],c['detail'])
    print('R6.1 OUTPUT CHECK:',status)
    if status!='PASS':raise SystemExit(2)

if __name__=='__main__':main()
