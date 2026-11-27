"""Reviewer-driven unit checks; no use of real RADIal data or fabricated scores."""
import numpy as np
import pytest
from radial_tiv.geometry import Geometry,project_occupancy
from radial_tiv.planning import inflated_occupancy,clearance_risk,astar_4
from radial_tiv.calibration import reliability
from radial_tiv.vehicle import footprint_intersects,footprint_path_audit,vehicle_config
from radial_tiv.benchmark import read_episodes,make_conditions,paired_main_comparisons


def test_conservative_bbox_vs_bilinear_inside_seen():
    g=Geometry();p=np.zeros((256,224),dtype=np.float32)
    p[30:35,110]=1.;p[80:90,130]=.72
    bilinear,mask=project_occupancy(p,g,'bilinear')
    bound,mask2=project_occupancy(p,g,'max_overlap_bound')
    assert np.array_equal(mask,mask2)
    assert np.all(bound[mask]+1e-6>=bilinear[mask])
    assert np.all((0<=bound)&(bound<=1))
    assert bound[~mask].min()==1.


def test_inflation_and_clearance_are_separate_controls():
    b=np.zeros((21,21),bool);b[10,10]=True
    inflated=inflated_occupancy(b,.4,.2)
    assert inflated.sum()==13
    assert inflated[10,12] and not inflated[10,13]
    risk=clearance_risk(b,.2,decay_m=.8)
    assert risk[10,10]>risk[10,12]>risk[10,19]
    assert len([c for c in make_conditions() if c['suite']=='inflation'])==3


def test_astar_expansion_audit_and_admissible_heuristic():
    blocked=np.zeros((12,12),bool);risk=np.zeros((12,12),np.float32)
    a,stats=astar_4(blocked,risk,(1,1),(9,9),.2,return_info=True)
    assert a[0]==(1,1) and a[-1]==(9,9)
    assert len(a)==17 and stats['expanded']>=17
    assert np.isclose((len(a)-1)*.2,3.2)
    blocked[:,6]=True
    b,stats2=astar_4(blocked,risk,(1,1),(9,9),.2,return_info=True)
    assert b is None and stats2['expanded']>0


def test_calibration_scores_perfect_and_shifted():
    gt=np.array([[0,1],[1,0]],float)
    count,p,y,brier,n=reliability(gt,gt,10)
    assert brier==0 and n==4
    count,p,y,brier,n=reliability(1-gt,gt,10)
    assert brier==4


def test_vehicle_inside_map_and_footprint_collision():
    g=Geometry();b=np.zeros((200,200),bool)
    hit,out=footprint_intersects(b,g,10.,0.,0.,4.5,1.8)
    assert not hit and not out
    row,col=g.to_cell(10.,0.);b[row,col]=True
    hit,out=footprint_intersects(b,g,10.,0.,0.,4.5,1.8)
    assert hit and not out
    p=[g.to_cell(10.,0.),g.to_cell(10.2,0.)]
    assert footprint_path_audit(p,b,g,vehicle_config())['static_footprint_collision']==1


def test_episode_id_cannot_escape_output_directory(tmp_path):
    f=tmp_path/'episodes.csv'
    f.write_text('episode_id,frame_id,start_x_m,start_y_m,goal_x_m,goal_y_m\n'
                 '../out,010001,1,0,10,0\n',encoding='utf8')
    with pytest.raises(ValueError,match='Unsafe episode_id'):
        read_episodes(f)


def test_cluster_ci_not_claimed_with_one_sequence():
    rows=[]
    for i in range(4):
        for p in ('pred_astar','pointwise','density_only','density','speed'):
            rows.append(dict(suite='main',episode_id=str(i),sequence_id='onlyseq',
                policy=p,safe_success=int(p!='pred_astar')))
    table=paired_main_comparisons(rows,bootstrap=10)
    assert table and all(r['n_clusters']==1 for r in table)
    assert all(np.isnan(r['ci_95_low_pp']) for r in table)
