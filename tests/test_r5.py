"""R5 safety and geometric regression tests; these are NOT RADIal experiments."""
import math
import numpy as np
import pytest
from radial_tiv.geometry import Geometry
from radial_tiv.r4_vehicle import exact_rectangle_grid_hit
from radial_tiv.r5_lattice import (LatticeSettings,FootprintMap,lattice_search,
                                    integrate,audit_poses,track_poses,path_length)
from radial_tiv.vehicle import vehicle_config

G=Geometry(x_min=0,x_max=20,y_min=-10,y_max=10,resolution=.2)
CAR=vehicle_config()

def test_sat_broadphase_matches_direct():
    rng=np.random.default_rng(5221);grid=rng.random((100,100))<.11
    check=FootprintMap(grid,G,4.5,1.8)
    for _ in range(120):
        x=float(rng.uniform(.3,19.7));y=float(rng.uniform(-9.7,9.7));yaw=float(rng.uniform(-math.pi,math.pi))
        assert check.hit(x,y,yaw)==exact_rectangle_grid_hit(grid,G,x,y,yaw,4.5,1.8)[0]

def test_straight_forward_reaches_and_is_collision_free():
    blocked=np.zeros((100,100),bool);risk=np.zeros_like(blocked,float)
    settings=LatticeSettings(primitive_length_m=.6,collision_step_m=.1,max_expansions=1500)
    poses,metrics=lattice_search(blocked,risk,G,(5.,0.,0.),(12.,0.),CAR,settings)
    assert poses is not None and metrics['reason']=='success'
    assert math.hypot(poses[-1][0]-12.,poses[-1][1])<=settings.goal_tolerance_m
    assert all(not FootprintMap(blocked,G,4.5,1.8).hit(*p) for p in poses)
    assert path_length(poses)>0
    assert audit_poses(poses,blocked,G,CAR)['footprint_label_hit']==0
    tracker,_=track_poses(poses,blocked,G,CAR)
    assert tracker['tracker_reached']==1
    assert tracker['tracker_collision']==0

def test_invalid_start_blocked():
    blocked=np.zeros((100,100),bool);blocked[50,25]=1
    poses,info=lattice_search(blocked,np.zeros_like(blocked,float),G,(5.,0.,0.),(12.,0.),CAR,LatticeSettings())
    assert poses is None and info['reason']=='predicted_invalid_start'

def test_vehicle_kinematics_steer_bound_and_speed():
    step=.6;maxs=math.radians(CAR['max_steer_deg'])
    route=integrate((5,0,0),maxs,step,CAR['wheelbase_m'],6)
    yaw_expected=step*math.tan(maxs)/CAR['wheelbase_m']
    assert abs(route[-1][2]-yaw_expected)<1e-10
    assert max(np.linalg.norm(np.subtract(a[:2],b[:2])) for a,b in zip([(5,0,0)]+route,route))<=.101

def test_reject_wrong_config():
    with pytest.raises(ValueError):LatticeSettings(allow_reverse=True)
    with pytest.raises(ValueError):LatticeSettings(collision_step_m=0)
