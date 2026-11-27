import numpy as np
import pytest
from radial_tiv.r6_analysis import classify,paired_cluster_bootstrap
from radial_tiv.r5_lattice import lattice_search,LatticeSettings,FootprintMap
from radial_tiv.geometry import Geometry
from scripts.r6_fftradnet_gate import normal_id,ids_from_manifest,load_fft
from scripts.r6_source_preprocessing_audit import selected

def test_r6_four_way_pairing():
    assert classify({'gt_planner_failed':0},{'planner_failed':0})=='both_return_path'
    assert classify({'gt_planner_failed':0},{'planner_failed':1})=='pred_no_path_gt_lattice_returned'
    assert classify({'gt_planner_failed':1},{'planner_failed':0})=='pred_returned_gt_lattice_no_path'
    assert classify({'gt_planner_failed':1},{'planner_failed':1})=='both_no_path'

def test_gt_search_uses_actual_unmodified_r5_lattice():
    geom=Geometry();occ=np.zeros((200,200),bool);risk=np.zeros_like(occ,float)
    car={'length_m':4.5,'width_m':1.8,'wheelbase_m':2.7,'max_steer_deg':30}
    config=LatticeSettings(max_expansions=200,goal_tolerance_m=0.8)
    out,stats=lattice_search(occ,risk,geom,(8,0,0),(12,0),car,config,lambda_risk=1)
    assert out is not None and stats['reason']=='success'
    assert len(out)>2
    assert FootprintMap(occ,geom,4.5,1.8).hit(8,0,0) is False

def test_cluster_bootstrap_does_not_pool_frames():
    rows=[]
    for seq,gt,pr in [('a',1,0),('b',1,1)]:
        rows.append({'seed':'seed_0000','method':'m','sequence_id':seq,
                    'gt_vehicle_safe_success':gt,'pred_vehicle_safe_success':pr})
    out=paired_cluster_bootstrap(rows,'m','seed_0000',draws=99)
    assert out['n_sequences']==2
    assert out['delta_pred_minus_gt_vehicle_safe_pp']==-50.0

def test_fft_gate_ids_strict(tmp_path):
    p=tmp_path/'ids.csv';p.write_text('frame_id\n1\n2\n')
    assert ids_from_manifest(p)=={'000001','000002'}
    p.write_text('frame_id\n1\n000001\n')
    with pytest.raises(RuntimeError,match='Duplicate'):ids_from_manifest(p)
    assert normal_id('125.0')=='000125'

def test_fft_refuses_nonprobability(tmp_path):
    p=tmp_path/'p_free_000001.npy';np.save(p,np.full((256,224),1.5,np.float32))
    with pytest.raises(ValueError,match='invalid'):load_fft(p)

def test_sampled_audit_covers_each_split():
    rows=[dict(frame_id=str(i),split=('train','val','test')[i%3]) for i in range(20)]
    sample=selected(rows,9)
    assert len(sample)==9
    assert {r['split'] for r in sample}=={'train','val','test'}
    assert selected(rows,9)==sample
