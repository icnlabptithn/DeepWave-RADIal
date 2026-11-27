"""R6.2 focused factorial and failure-attribution checks (no radar dataset)."""
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SRC=ROOT/'scripts/r6_2_full_factorial.py'
spec=importlib.util.spec_from_file_location('r6_2',str(SRC))
r6=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r6)


def test_unmodified_lattice_32_and_64():
    settings=json.loads((ROOT/'configs/r5_vehicle.json').read_text())
    c,car=r6.check_configuration(settings)
    assert c.heading_bins==32 and c.primitive_length_m==.6
    alt=replace(c,heading_bins=64)
    assert alt.heading_bins==64 and alt.xy_bin_m==c.xy_bin_m
    assert alt.max_expansions==c.max_expansions and alt.collision_step_m==c.collision_step_m


def test_invalid_variant_is_rejected():
    settings=json.loads((ROOT/'configs/r5_vehicle.json').read_text())
    settings['lattice']['primitive_length_m']=.3
    with pytest.raises(RuntimeError,match='0.6'):r6.check_configuration(settings)


def synthetic_result(episode,seed,h,mp,c,success):
    return {'seed':seed,'episode_id':episode,'sequence_id':'seqA',
            'heading_bins':str(h),'map_source':mp,'cost_source':c,
            'returned':str(int(success)),'vehicle_safe_success':str(int(success)),
            'search_ms':'2','search_expansions':'4',
            'search_reason':'success' if success else 'search_exhausted',
            'outcome':'vehicle_safe_success' if success else 'search_exhausted'}


def test_factorial_pairing_is_twelve_unique_contrasts_per_episode():
    rows=[]
    for seed in ('seed_0000','seed_0001','seed_0002'):
        for h in r6.HEADINGS:
            for mp in r6.MAPS:
                for cost in r6.COSTS:
                    succeed=(mp=='gt' or h==64)
                    rows.append(synthetic_result('ep0',seed,h,mp,cost,succeed))
    pairs=r6.pairing(rows)
    assert len(pairs)==36
    assert sum(p['comparison_factor']=='map' for p in pairs)==12
    assert sum(p['comparison_factor']=='cost' for p in pairs)==12
    assert sum(p['comparison_factor']=='heading' for p in pairs)==12
    # GT -> predicted degrades at 32 bins for both policies.
    assert all(p['delta_B_minus_A_returned']==-1 for p in pairs
         if p['comparison_factor']=='map' and p['held_fixed_1']==32)


def test_cluster_bootstrap_uses_sequences_not_individual_seeds():
    rows=[]
    for episode in range(5):
        for seed in ('seed_0000','seed_0001','seed_0002'):
            rows.append({'sequence_id':'A' if episode<3 else 'B',
                         'delta_B_minus_A_returned':1 if episode<3 else -1})
    lo,hi=r6.ci_cluster(rows,'returned',500,11)
    assert lo<=-100 and hi>=100


def test_paired_delta_direction():
    a=synthetic_result('ep0','seed_0000',32,'gt','uniform',False)
    b=synthetic_result('ep0','seed_0000',32,'pred','uniform',True)
    r=r6.pair_one(a,b,'map','seed_0000','ep0',32,'uniform','gt','pred')
    assert r['delta_B_minus_A_returned']==1
    assert r['B_returned']==1
    assert r['discordant_returned']==1
