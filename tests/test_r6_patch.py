"""R6.1 regressions: radar shape contract and GT-failure diagnostic."""
import numpy as np
from scripts.r6_source_preprocessing_audit import check_input_label_layout
from scripts.r6_gt_failure_diagnostic import build_triage, diagnostic_variants, run_trial
from radial_tiv.r5_lattice import LatticeSettings
from radial_tiv.geometry import Geometry


def test_radar_and_label_have_distinct_spatial_shapes():
    assert check_input_label_layout((512,256,16),(512,256,32),(256,224),(256,224))==[]
    assert check_input_label_layout((512,256,16),(512,256,16),(256,224),(256,224))[0].startswith('radar_input_shape_mismatch')
    assert check_input_label_layout((512,256,16),(512,256,32),(128,224),(256,224))[0].startswith('free_space_label_shape_mismatch')
    assert check_input_label_layout((512,256),(512,256,32),(256,224),(256,224))==['raw_radar_not_3D_HWC']


def test_diagnostic_variants_keep_base_untouched():
    c=LatticeSettings()
    mods=dict(diagnostic_variants(c))
    assert mods['exact_replay']==c
    assert mods['finer_xy_only'].xy_bin_m==.2
    assert mods['finer_heading_only'].heading_bins==64
    assert mods['shorter_primitive_only'].primitive_length_m==.3
    assert mods['combined_refinement'].max_expansions==c.max_expansions
    assert c.xy_bin_m==.4 and c.heading_bins==32


def test_triage_keeps_seed_pairs_separate():
    g=[{'episode_id':'r3_00001','frame_id':'000001','sequence_id':'seqA',
        'gt_search_reason':'search_exhausted','gt_search_expansions':'8','gt_search_generated':'12'}]
    p=[{'episode_id':'r3_00001','seed':f'seed_{i:04d}',
        'method':'bilinear_occ_vehicle','pred_planner_failed':'0',
        'pred_vehicle_safe_success':str(int(i!=2)), 'pred_failure_reason':'vehicle_safe_success'}
       for i in range(3)]
    rows,details,summary=build_triage(g,p)
    assert len(rows)==1 and len(details)==3
    assert rows[0]['pred_returned_n']==3
    assert rows[0]['pred_vehicle_safe_n']==2


def test_actual_finite_gt_lattice_failed_episode_diagnostic(tmp_path):
    """Construct a narrow free corridor; no reverse motion => no GT path behind start."""
    geom=Geometry()
    r=((np.arange(256)+.5)/256*geom.r_max)[:,None]
    th=((np.arange(224)+.5)/224-.5)[None,:]*np.deg2rad(geom.theta_total_deg)
    x=r*np.cos(th);y=r*np.sin(th)
    occ=(~((x>4)&(x<18)&(np.abs(y)<1.45))).astype(np.float32)
    source=tmp_path/'seed_0000'/'predictions';source.mkdir(parents=True)
    np.savez_compressed(source/'000003.npz',p_occ=np.zeros_like(occ),gt_occ=occ,
                        sequence_id=np.asarray('seqA'))
    ep={'episode_id':'r3_00000','frame_id':'000003','sequence_id':'seqA',
        'start_x_m':8.,'start_y_m':0.,'goal_x_m':6.,'goal_y_m':0.,'start_yaw_rad':0.}
    car={'length_m':4.5,'width_m':1.8,'wheelbase_m':2.7,'max_steer_deg':30.,
       'tracking_speed_mps':3.,'dt_s':.05,'max_duration_s':45.,'goal_tolerance_m':.5,
       'lookahead_m':3.5,'max_tracking_error_m':1.5}
    out=run_trial(ep,source,geom,car,LatticeSettings(),'exact_replay')
    assert out['reason']=='search_exhausted'
    assert out['returned']==0
