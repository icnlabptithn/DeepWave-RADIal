"""Deterministic qualitative figures for first N episodes only (no cherry picking)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from .r4_plot import rectangle_vertices


def save_figure(path,geom,gt_map,pred_map,episode,method,poses,tracking,car,outcome):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    extent=(geom.x_min,geom.x_max,geom.y_min,geom.y_max)
    for ax,field,name in zip(axes,[gt_map,pred_map],['GT occupancy labels','Predicted Cartesian occupancy score']):
        ax.imshow(field,origin='lower',extent=extent,cmap='gray_r',vmin=0,vmax=1,interpolation='nearest')
        if poses:
            pp=np.asarray(poses)
            ax.plot(pp[:,0],pp[:,1],color='#f97316',linewidth=1.3,label='Vehicle-aware reference')
            for idx in sorted(set(np.linspace(0,len(pp)-1,min(7,len(pp)),dtype=int))):
                verts=rectangle_vertices(*pp[idx,:3],car['length_m'],car['width_m'])
                ax.add_patch(Polygon(verts,edgecolor='#ef4444',facecolor='none',lw=.7))
        if tracking:
            tr=np.asarray([(p['x_m'],p['y_m']) for p in tracking])
            ax.plot(tr[:,0],tr[:,1],color='#0ea5e9',linewidth=1,label='Bicycle tracking')
        ax.scatter([episode['start_x_m']],[episode['start_y_m']],s=30,c='#16a34a',label='Start')
        ax.scatter([episode['goal_x_m']],[episode['goal_y_m']],s=40,marker='x',c='#dc2626',label='Goal')
        ax.set_xlim(geom.x_min,geom.x_max);ax.set_ylim(geom.y_min,geom.y_max)
        ax.set_xlabel('Forward x (m)');ax.set_ylabel('Lateral y (m)');ax.set_title(name)
        ax.grid(alpha=.15)
    axes[0].legend(loc='lower right',fontsize=7)
    fig.suptitle(f"{episode['episode_id']} | {method} | {outcome}",fontsize=10)
    fig.savefig(path,dpi=150);plt.close(fig)
