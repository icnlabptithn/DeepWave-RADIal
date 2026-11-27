import numpy as np
from radial_edge_nav.src.geom.polar_to_cart import polar_to_cartesian_resample
from radial_tiv.geometry import Geometry,project_occupancy
from radial_tiv.planning import astar_4,risk_field,binary_density
from radial_tiv.benchmark import make_conditions

def test_grid_and_boundary():
    g=Geometry()
    x,y=g.axes()
    assert len(x)==len(y)==200
    p=np.zeros((256,224),dtype=np.float32)
    q,vis=project_occupancy(p,g,'bilinear','occupied')
    assert q.shape==(200,200)
    assert not vis[0,0] and q[0,0]==1.
    assert vis[100,10] and q[100,10]==0.
    q2,xx,yy=polar_to_cartesian_resample(p)
    assert np.array_equal(q,q2)
    assert np.array_equal(xx,x) and np.array_equal(yy,y)

def test_outside_ablation_and_projection():
    p=np.ones((256,224),dtype=np.float32)*0.2
    g=Geometry()
    occ,_=project_occupancy(p,g,'nearest','occupied')
    free,_=project_occupancy(p,g,'nearest','free')
    assert occ[0,0]==1. and free[0,0]==0.
    conservative,_=project_occupancy(p,g,'conservative5','occupied')
    assert np.all(conservative>=0) and np.all(conservative<=1)

def test_feasibility_separate_from_cost():
    blocked=np.zeros((6,6),bool);blocked[3,:5]=True
    r=np.ones((6,6),np.float32)
    p0=astar_4(blocked,r,(0,0),(5,5),.2,lambda_risk=0.)
    p1=astar_4(blocked,r,(0,0),(5,5),.2,lambda_risk=10.)
    assert bool(p0)==bool(p1)
    blocked[3,:]=True
    assert astar_4(blocked,r,(0,0),(5,5),.2,lambda_risk=0.) is None
    assert astar_4(blocked,r,(0,0),(5,5),.2,lambda_risk=10.) is None

def test_speed_not_identical_with_variation():
    p=np.zeros((6,6),dtype=np.float32);p[2:4,2:4]=0.7
    b=p>=0.5
    d=risk_field(p,b,mode='density')
    s10=risk_field(p,b,mode='speed',speed_mps=10.)
    s20=risk_field(p,b,mode='speed',speed_mps=20.)
    assert np.allclose(d,s10)  # this must be disclosed, not labelled independent improvement
    assert not np.allclose(d,s20)
    assert np.all(s20>=d)
    assert np.isclose(binary_density(np.ones((3,3),bool))[0,0],1.)

def test_suites():
    cc=make_conditions()
    assert len([c for c in cc if c['suite']=='main'])==6
    assert all(c['lambda_risk']>=0 for c in cc)
