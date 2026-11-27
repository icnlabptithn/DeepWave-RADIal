"""R3 regression tests for revised controlled episode generation and vehicle audit."""
import numpy as np
import pytest
from radial_tiv.geometry import Geometry
from radial_tiv.io import atomic_npz,atomic_json
from radial_tiv.episode_generation import candidate_centres,generate
from radial_tiv.benchmark import evaluate_episodes,make_conditions
from radial_tiv.vehicle import pure_pursuit_audit, vehicle_config


def test_vehicle_footprint_erosion_rejects_unsafe_centre():
    g=Geometry(); b=np.zeros((200,200),bool)
    b[100,105]=True
    valid=candidate_centres(b,g,length_m=4.5,width_m=1.8)
    assert not valid[100,100]
    assert valid[100,145]
    assert not valid[0,145]


def test_fixed_endpoints_never_gt_relocate(tmp_path):
    g=Geometry(); gt=np.zeros((256,224),np.float32)
    # GT occupied everywhere: no static start/goal should be made free through relocation.
    gt[:]=1.
    d=tmp_path/'pred';d.mkdir()
    atomic_npz(d/'000001.npz',p_occ=np.zeros_like(gt),gt_occ=gt,speed_mps=np.array(10.))
    e=dict(episode_id='e0',frame_id='000001',start_x_m=10.,start_y_m=0.,
           goal_x_m=25.,goal_y_m=0.,speed_mps=None)
    main=[c for c in make_conditions() if c['suite']=='main' and c['policy']=='gt_astar']
    rows=evaluate_episodes([e],d,g,main,endpoint_mode='fixed',fixed_speed_mps=10.)
    assert rows[0]['failed']==1 and rows[0]['reason']=='blocked_endpoint'
    assert rows[0]['start_reloc_m']==0 and rows[0]['goal_reloc_m']==0


def test_fails_closed_without_any_vehicle_valid_scene(tmp_path):
    d=tmp_path/'pred';d.mkdir()
    atomic_json(d/'_protocol.json',{'input':'toy'})
    p=np.ones((256,224),np.float32)
    for i in range(2):
        atomic_npz(d/f'{i:06d}.npz',p_occ=p,gt_occ=p,
                   sequence_id=np.array(f'seq{i}'),difficulty=np.array(0))
    cfg={'geometry':dict(r_max=103.,theta_total_deg=89.6,x_min=0.,x_max=40.,
                         y_min=-20.,y_max=20.,resolution=.2)}
    with pytest.raises(RuntimeError,match=r'Only 0/2 valid'):
        generate(cfg,d,tmp_path/'episodes.csv',n=2,seed=0,assumed_speed=10.)
    assert not (tmp_path/'episodes.csv').exists()
    assert (tmp_path/'episodes_selection_audit.csv').exists()
    assert (tmp_path/'episodes_selection_report.json').exists()


def test_pure_pursuit_uses_manifest_initial_heading_and_validates_final_footprint():
    g=Geometry();car=vehicle_config();b=np.zeros((200,200),bool)
    path=[g.to_cell(10.+.2*k,0.) for k in range(45)]
    output=pure_pursuit_audit(path,b,g,car,initial_yaw=0.)
    assert 'tracker_steer_saturation_steps' in output
    assert output['tracker_footprint_collision']==0
    assert output['tracker_reached']==1
    # Block the car at the start; the model must report it, not discard first frame.
    b[g.to_cell(10.,0.)]=True
    output=pure_pursuit_audit(path,b,g,car,initial_yaw=0.)
    assert output['tracker_footprint_collision']==1


def test_orphaned_metadata_must_match_to_resume(tmp_path):
    # A mismatched sidecar from another protocol must not be overwritten.
    pred=tmp_path/'p';pred.mkdir()
    atomic_json(pred/'_protocol.json',{'input':'A'})
    for i in range(2):
        z=np.ones((256,224),np.float32)
        atomic_npz(pred/f'{i:06d}.npz',p_occ=z,gt_occ=z,
                   sequence_id=np.array(f's{i}'))
    atomic_json(tmp_path/'episodes.json',{'n':2,'seed':999})
    cfg={'geometry':dict(r_max=103.,theta_total_deg=89.6,x_min=0.,x_max=40.,
                         y_min=-20.,y_max=20.,resolution=.2)}
    with pytest.raises(RuntimeError,match='Orphaned episode metadata'):
        generate(cfg,pred,tmp_path/'episodes.csv',n=2,seed=0)
