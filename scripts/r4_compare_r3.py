#!/usr/bin/env python3
"""Pair original R3 vehicle-audit with R4 exact SAT on SAME episode/policy.

Requires original R3 vehicle CSV; never compares aggregates from different
manifests. Writes both per-episode differences and seed-level tables.
"""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radial_tiv.io import atomic_csv,read_csv,sha_file,atomic_json,ensure_protocol


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--r3-root',required=True,help='R3_fixed_300_fix1/ (contains seed_0000/vehicle/fixed/)')
    p.add_argument('--r4-root',required=True,help='R4 output/ (contains primary/seed_0000/)')
    p.add_argument('--out',required=True)
    args=p.parse_args();r3=Path(args.r3_root);r4=Path(args.r4_root);out=Path(args.out)
    # Same strict source identity on rerun; allows crash-safe regeneration of
    # the two reports after a power loss without clearing completed files.
    source_files=[]
    for r4f in sorted((r4/'primary').glob('seed_*/vehicle_R4_per_episode.csv')):
        r3f=r3/r4f.parent.name/'vehicle'/'fixed'/'vehicle_per_episode.csv'
        if not r3f.is_file():raise FileNotFoundError(r3f)
        source_files.extend([(str(r4f.resolve()),sha_file(r4f)),
                             (str(r3f.resolve()),sha_file(r3f))])
    ensure_protocol(out,dict(action='r4_compare_r3',code_sha=sha_file(__file__),
                             source_file_hashes=source_files,
                             r4_protocol_sha=sha_file(r4/'_protocol.json')))
    rows=[];summary=[]
    for r4f in sorted((r4/'primary').glob('seed_*/vehicle_R4_per_episode.csv')):
        seed=r4f.parent.name;r3f=r3/seed/'vehicle'/'fixed'/'vehicle_per_episode.csv'
        if not r3f.is_file():raise FileNotFoundError(f'Missing R3 original: {r3f}')
        old=read_csv(r3f);new=read_csv(r4f)
        oldindex={(r['episode_id'],r['condition_id']):r for r in old}
        newindex={(r['episode_id'],r['condition_id']):r for r in new}
        # R4 reruns the subset of R3 baseline conditions; all must be paired.
        missing=[k for k in newindex if k not in oldindex]
        if missing:raise RuntimeError(f'R4 comparison not aligned to R3: {seed}, {missing[:3]}')
        current=[]
        for key,n in sorted(newindex.items()):
            o=oldindex[key]
            if o.get('frame_id')!=n.get('frame_id'):
                raise RuntimeError(f'Frame mismatch in {seed}/{key}')
            # R3 vehicle_success condition differs in SAT and trajectory model;
            # these are diagnostic discordances, not an algorithm improvement.
            item=dict(seed=seed,episode_id=key[0],condition_id=key[1],frame_id=n['frame_id'],
                r3_static_raster_hit=o.get('static_footprint_collision'),
                r4_raster_waypoint_hit=n['r3_raster_waypoint_hit'],
                r4_exact_waypoint_hit=n['exact_waypoint_hit'],
                r4_exact_swept_hit=n['exact_swept_hit'],
                r3_vehicle_safe_success=o['vehicle_safe_success'],
                r4_vehicle_safe_success=n['vehicle_safe_success'],
                r3_tracker_hit=o.get('tracker_footprint_collision'),
                r4_tracker_exact_hit=n['tracker_exact_collision'])
            current.append(item);rows.append(item)
        for cid in sorted({x['condition_id'] for x in current}):
            grp=[x for x in current if x['condition_id']==cid]
            n=len(grp)
            i=lambda field:sum(int(x[field]) for x in grp if x.get(field,'') not in ('',None))
            summary.append(dict(seed=seed,condition_id=cid,n=n,
                r3_raster_hit_n=i('r3_static_raster_hit'),
                r4_raster_hit_n=i('r4_raster_waypoint_hit'),
                r4_exact_waypoint_hit_n=i('r4_exact_waypoint_hit'),
                r4_exact_swept_hit_n=i('r4_exact_swept_hit'),
                r3_vehicle_safe_n=i('r3_vehicle_safe_success'),
                r4_vehicle_safe_n=i('r4_vehicle_safe_success'),
                r3_tracker_hit_n=i('r3_tracker_hit'),
                r4_tracker_hit_n=i('r4_tracker_exact_hit'),
                r3_to_r4_safe_improved_n=sum(x['r3_vehicle_safe_success']=='0' and x['r4_vehicle_safe_success']=='1' for x in grp),
                r3_to_r4_safe_worsened_n=sum(x['r3_vehicle_safe_success']=='1' and x['r4_vehicle_safe_success']=='0' for x in grp)))
    if not rows:raise RuntimeError('No R4 output files')
    atomic_csv(out/'R3_R4_paired_vehicle_per_episode.csv',rows)
    atomic_csv(out/'R3_R4_paired_vehicle_summary.csv',summary)
    atomic_json(out/'comparison_provenance.json',dict(r3_root=str(r3.resolve()),r4_root=str(r4.resolve()),
      r4_primary_sha=sha_file(r4/'_protocol.json'),
      interpret='Different footprint geometry/tracker; changes are diagnostic, not improvement from a new planner'))
    print('Paired vehicle audit exported',out,len(rows),'rows')

if __name__=='__main__':main()
