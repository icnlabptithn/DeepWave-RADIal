"""R4 independent geometry/selection/regression checks; no real RADIal required."""
import math
import numpy as np
import pytest
from radial_tiv.geometry import Geometry
from radial_tiv.vehicle import footprint_intersects,vehicle_config
from radial_tiv.r4_vehicle import (exact_rectangle_grid_hit,path_vehicle_audit,
                                  classify_outcome,pure_pursuit_exact)
from radial_tiv.r4_hard import geometric_features,check_settings
from radial_tiv.planning import astar_4


def geom():return Geometry(x_min=0.,x_max=20.,y_min=0.,y_max=20.,resolution=0.5)


def test_sat_core_axis_aligned_and_map_boundary():
    g=geom();blocked=np.zeros((40,40),bool);blocked[20,20]=True
    assert exact_rectangle_grid_hit(blocked,g,10.25,10.25,0.,2.,1.)[0]
    assert not exact_rectangle_grid_hit(blocked,g,16.,16.,0.,2.,1.)[0]
    assert exact_rectangle_grid_hit(blocked,g,0.5,10.,0.,4.,1.)[:2]==(True,True)


def test_sat_vs_shapely_independent_oracle():
    shapely=pytest.importorskip('shapely')
    from shapely.geometry import Polygon,box
    g=geom();blocked=np.zeros((40,40),bool)
    cells=[(8,8),(11,14),(20,24),(32,5)]
    for r,c in cells:blocked[r,c]=True
    polys=[box(c*.5,r*.5,(c+1)*.5,(r+1)*.5) for r,c in cells]
    rng=np.random.default_rng(47)
    for _ in range(120):
        x,y=rng.uniform(3,17,size=2);yaw=rng.uniform(-math.pi,math.pi)
        length,width=2.5,1.25
        c,s=math.cos(yaw),math.sin(yaw)
        rect=Polygon([(x+c*u-s*v,y+s*u+c*v) for u,v in
                     [(-length/2,-width/2),(length/2,-width/2),
                      (length/2,width/2),(-length/2,width/2)]])
        expected=any(rect.intersects(poly) for poly in polys)
        got,oob,_=exact_rectangle_grid_hit(blocked,g,x,y,yaw,length,width)
        assert not oob and got==expected


def test_sat_not_raster_margin_false_positive():
    g=geom();blocked=np.zeros((40,40),bool);blocked[20,20]=True
    # Axially offset: inflated radial R3 approximation can touch while SAT doesn't.
    found=False
    for x in np.arange(9.9,12.,.07):
        for y in np.arange(9.9,12.,.11):
            a,_=footprint_intersects(blocked,g,x,y,math.pi/4,2.,1.)
            b,o,_=exact_rectangle_grid_hit(blocked,g,x,y,math.pi/4,2.,1.)
            found|=(a and not b and not o)
    assert found


def test_sweep_never_less_than_exact_waypoints():
    g=geom();blocked=np.zeros((40,40),bool);blocked[23,23]=True
    path=[(20,20),(20,21),(20,22),(21,22),(22,22)]
    car={'length_m':1.0,'width_m':.7}
    a=path_vehicle_audit(path,blocked,g,car,0.,.15)
    assert a['returned']==1
    assert a['exact_swept_hit']>=a['exact_waypoint_hit']
    assert a['sweep_test_n']>=len(path)


def test_vehicle_failure_reason_exclusivity():
    geometric={'exact_waypoint_hit':0,'exact_swept_hit':0}
    track={'tracker_exact_collision':0,'tracker_reached':1,'tracker_within_error_limit':1}
    assert classify_outcome(0,False,geometric,track)=='vehicle_safe_success'
    assert classify_outcome(1,False,geometric,track)=='planner_failure'
    geometric['exact_waypoint_hit']=1
    assert classify_outcome(0,False,geometric,track)=='static_waypoint_collision'
    geometric['exact_waypoint_hit']=0;geometric['exact_swept_hit']=1
    assert classify_outcome(0,False,geometric,track)=='static_interpolation_collision'
    assert classify_outcome(0,True,geometric,track)=='invalid_start_pose'


def test_gt_hardness_requires_structural_obstruction_and_proximity():
    g=geom();blocked=np.zeros((40,40),bool)
    start=(20,8);goal=(20,32)
    path=astar_4(blocked,np.zeros_like(blocked,dtype=float),start,goal,.5,lambda_risk=0)
    conf=check_settings({'min_direct_chord_blocked_fraction':.03,
      'min_excess_detour_ratio':.03,'min_near_obstacle_fraction':.1,
      'near_obstacle_distance_m':1.5})
    f=geometric_features(blocked,path,start,goal,g,conf)
    assert f['hard_eligible']==0
    blocked[20,19:22]=True
    path2=astar_4(blocked,np.zeros_like(blocked,dtype=float),start,goal,.5,lambda_risk=0)
    f2=geometric_features(blocked,path2,start,goal,g,conf)
    assert f2['hard_by_chord']==1 and f2['hard_eligible']==1


def test_exact_tracker_reports_termination():
    g=geom();blocked=np.zeros((40,40),bool)
    car=vehicle_config();car.update(length_m=1.,width_m=.6,tracking_speed_mps=1.,
       dt_s=.05,max_duration_s=9.)
    path=[(20,i) for i in range(5,18)]
    result=pure_pursuit_exact(path,blocked,g,car,initial_yaw=0.)
    assert result['tracker_steps']>0
    assert result['tracker_termination'] in {'reached','timeout','collision_occupied','collision_oob'}
    assert result['tracker_exact_collision'] in (0,1)
