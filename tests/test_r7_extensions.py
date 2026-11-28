"""Regression tests for R7; inputs are synthetic and never publication results."""
import numpy as np
import pytest
from radial_tiv.geometry import Geometry
from scripts.r7_temporal_registered_replay import (
    transform_world_to_local,transform_local_to_world,warp_previous_map,load_registration)
from scripts.r7_paired_path_analysis import group_stats,contrast_keys
from scripts.r7_fft_matched_report import evaluate_fft_gate
from scripts.r7_spatial_error_audit import frame_diagnostic
from radial_tiv.r5_lattice import LatticeSettings


def test_world_pose_roundtrip():
    xy=(2.,3.);origin=(10.,-4.,.61)
    p=transform_local_to_world(*xy,*origin)
    assert transform_world_to_local(*p,*origin)==pytest.approx(xy)


def test_warp_identity_probability():
    geom=Geometry()
    z=np.random.default_rng(0).uniform(0,1,(200,200)).astype('float32')
    w,v=warp_previous_map(z,(0.,0.,0.),(0.,0.,0.),geom)
    assert v==1
    assert np.max(abs(z-w))<1e-5


def test_warp_translated_map_marks_new_coverage_occupied():
    geom=Geometry();z=np.zeros((200,200),np.float32)
    w,v=warp_previous_map(z,(0.,0.,0.),(1.,0.,0.),geom)
    assert .90<v<1
    assert np.all(w[:,-1]==1.)


def test_registered_data_requires_measured_pose(tmp_path):
    f=tmp_path/'registration.csv';f.write_text('frame_id,sequence_id,timestamp_s\n000001,s,0\n')
    with pytest.raises(ValueError,match='missing'):load_registration(f)


def test_paired_arm_number_and_quantiles():
    assert len(contrast_keys())==12
    assert group_stats([1,2,3])['median']==2
    assert group_stats([])['n']==0


def test_fft_is_blocked_without_provenance():
    with pytest.raises(RuntimeError,match='BLOCKED'):evaluate_fft_gate({'status':'BLOCKED','reasons':['no weights']},{})
    with pytest.raises(RuntimeError,match='BLOCKED'):evaluate_fft_gate({'status':'PASS_DECLARED_AND_FILE_CHECKED'},
        {'completed':True,'smoke_not_for_paper':True,'run_planner':True,'test_frames_evaluated':1035})


def test_spatial_diagnostic_checks_sampled_footprint():
    geom=Geometry()
    car={'length_m':4.5,'width_m':1.8,'wheelbase_m':2.7,'max_steer_deg':30.,
         'tracking_speed_mps':3.,'dt_s':.1,'max_duration_s':10.,'goal_tolerance_m':.8,
         'lookahead_m':2.,'max_tracking_error_m':2.}
    episode={'start_x_m':10.,'start_y_m':0.,'start_yaw_rad':0.,'goal_x_m':13.,'goal_y_m':0.}
    z=np.zeros((256,224),np.float32)
    d=frame_diagnostic(episode,z,z,geom,car,LatticeSettings(),'uniform')
    assert d['false_occ_fraction']==0
    assert d['false_free_fraction']==0
    assert d['start_blocked_gt']==0
    assert d['start_blocked_pred']==0
