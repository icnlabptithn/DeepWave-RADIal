from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .io import read_csv


def _flt(value):return float(value) if value not in ('',None) else float('nan')

def make_plots(benchmark_dir,out):
    bench=Path(benchmark_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=read_csv(bench/'summary.csv')
    def series(suite,policy,xkey,ykey):
        data=sorted([r for r in rows if r['suite']==suite and r['policy']==policy],key=lambda r:_flt(r[xkey]))
        return [_flt(v[xkey]) for v in data],[_flt(v[ykey]) for v in data]
    fig,ax=plt.subplots(figsize=(6.3,3.9))
    for policy,field,title in [('density','collision_pct_all','Collision (density)'),('pred_astar','fail_pct','Failure (A*)')]:
        x,y=series('threshold',policy,'threshold',field);ax.plot(x,y,'o-',label=title)
    ax.set(xlabel='Occupancy threshold',ylabel='Episodes (%)',title='Threshold sensitivity (paired episodes)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'fig_threshold.png',dpi=220);fig.savefig(out/'fig_threshold.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.3,3.9))
    for policy in ('density','speed'):
        x,y=series('lambda',policy,'lambda_risk','collision_pct_all');ax.plot(x,y,'o-',label=f'{policy} collision')
    x,y=series('lambda','density','lambda_risk','fail_pct');ax.plot(x,y,'--',label='Failure (fixed feasible set)')
    ax.set(xlabel='Risk weight lambda',ylabel='Episodes (%)',title='Cost-weight sensitivity (paired episodes)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'fig_lambda.png',dpi=220);fig.savefig(out/'fig_lambda.pdf');plt.close(fig)
    main=[r for r in rows if r['suite']=='main']
    fig,ax=plt.subplots(figsize=(7.1,4.1))
    ax.bar([r['policy'] for r in main],[_flt(r['safe_success_pct']) for r in main]);ax.set_ylabel('Safe success (% all episodes)')
    ax.tick_params(axis='x',labelrotation=25);fig.tight_layout();fig.savefig(out/'fig_safe_success.png',dpi=220);plt.close(fig)
    print('Plots written to',out)


def make_qualitative(predictions,episodes_csv,benchmark_dir,cfg,out):
    """Readable new Figure 1: coordinate units, shared axes and colorbars."""
    import numpy as np
    from .benchmark import read_episodes,load_maps,evaluate_episodes,make_conditions
    from .revision import geometry_from
    from .geometry import project_occupancy
    from .planning import binary_density
    from .io import atomic_json
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    episodes=read_episodes(episodes_csv)
    records=read_csv(Path(benchmark_dir)/'per_episode.csv')
    keys={(r['episode_id'],r['policy']):r for r in records if r['suite']=='main'}
    # Select by a PREDECLARED rule, not aesthetic hand-selection.
    selection='first_episode';chosen=episodes[0]
    for ep in episodes:
        a=keys.get((ep['episode_id'],'pred_astar'))
        b=keys.get((ep['episode_id'],'density'))
        if a and b and a['failed']=='0' and b['failed']=='0' and a['collision']=='1' and b['collision']=='0':
            chosen=ep;selection='first_pred_astar_collision_avoided_by_density';break
    geom=geometry_from(cfg);p,gt,speed=load_maps(Path(predictions)/(chosen['frame_id']+'.npz'))
    pred,seen=project_occupancy(p,geom,'bilinear','occupied')
    ref,_=project_occupancy(gt,geom,'bilinear','occupied')
    blocked=pred>=.5
    risk=pred+binary_density(blocked,5)
    conditions=[c for c in make_conditions() if c['suite']=='main' and c['policy'] in ('pred_astar','density','speed')]
    tracks=evaluate_episodes([chosen],predictions,geom,conditions,endpoint_mode='gt',
        fixed_speed_mps=10.,return_paths=True)
    fig,axes=plt.subplots(2,3,figsize=(14.,8.5))
    extent_cart=(geom.x_min,geom.x_max,geom.y_min,geom.y_max)
    polar_extent=(-geom.theta_total_deg/2,geom.theta_total_deg/2,geom.r_max,0.)
    panels=[(axes[0,0],1-gt,'GT free-space (polar)',polar_extent,'Azimuth (deg)','Range (m)'),
            (axes[0,1],1-p,'Predicted free-space (polar)',polar_extent,'Azimuth (deg)','Range (m)'),
            (axes[0,2],ref,'GT occupied (Cartesian)',extent_cart,'x (m)','y (m)'),
            (axes[1,0],pred,'Predicted occupancy (Cartesian)',extent_cart,'x (m)','y (m)'),
            (axes[1,1],risk,'Risk: occupancy + density',extent_cart,'x (m)','y (m)'),
            (axes[1,2],ref,'Planned paths vs GT (Cartesian)',extent_cart,'x (m)','y (m)')]
    for ax,array,title,extent,xlab,ylab in panels:
        im=ax.imshow(array,origin='upper' if 'polar' in title else 'lower',
               extent=extent,aspect='auto' if 'polar' in title else 'equal',
               cmap='viridis' if 'free-space' in title else 'magma')
        ax.set(title=title,xlabel=xlab,ylabel=ylab)
        fig.colorbar(im,ax=ax,fraction=.045,pad=.035)
    pathax=axes[1,2]
    for r in tracks:
        if not r['path_cells']:continue
        xy=np.asarray([geom.from_cell(*v) for v in r['path_cells']])
        pathax.plot(xy[:,0],xy[:,1],label=r['policy'],linewidth=2.2)
        pathax.scatter(xy[0,0],xy[0,1],s=25,marker='o',color='lime')
        pathax.scatter(xy[-1,0],xy[-1,1],s=25,marker='x',color='cyan')
    pathax.legend(loc='upper right',fontsize=8)
    fig.suptitle(f"Episode {chosen['episode_id']}, frame {chosen['frame_id']}; "
                 f"selection={selection}",fontsize=11)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(out/'fig_qualitative.png',dpi=220)
    fig.savefig(out/'fig_qualitative.pdf')
    plt.close(fig)
    atomic_json(out/'fig_qualitative_metadata.json',{'episode_id':chosen['episode_id'],
        'frame_id':chosen['frame_id'],'selection_rule':selection,
        'note':'Visualization of point-agent paths, not verified vehicle trajectories'})
