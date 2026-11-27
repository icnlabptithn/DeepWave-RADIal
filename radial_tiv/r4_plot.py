"""Deterministic, non-cherry-picked R4 audit images for the FIRST N episodes."""
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from .vehicle import path_xy


def rectangle_vertices(x,y,yaw,length,width):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([(x+c*u-s*v,y+s*u+c*v) for u,v in
              [(-length/2,-width/2),(length/2,-width/2),
               (length/2,width/2),(-length/2,width/2)]])


def plot_trace_case(out,geom,gt_blocked,p_occ,episode,policy,path,trace,car,stats):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    ext=[geom.x_min,geom.x_max,geom.y_min,geom.y_max]
    for ax,image,cmap,label in zip(axes,(gt_blocked,p_occ),('Greys','viridis'),
                                    ('GT occupied labels','Predicted occupancy score')):
        ax.imshow(image.astype(float),origin='lower',extent=ext,aspect='equal',cmap=cmap,
                  vmin=0,vmax=1,interpolation='nearest')
        if path:
            xy=path_xy(path,geom)
            ax.plot(xy[:,0],xy[:,1],linewidth=1.1,color='#e87d26',label='A* grid-centre path')
        if trace:
            xt=[float(r['x_m']) for r in trace];yt=[float(r['y_m']) for r in trace]
            ax.plot(xt,yt,linewidth=1.4,color='#24cbd5',label='Bicycle tracking')
            # Visualize actual finite footprint on a deterministic subset.
            for idx in sorted(set(np.linspace(0,len(trace)-1,min(7,len(trace)),dtype=int))):
                rec=trace[idx]
                verts=rectangle_vertices(float(rec['x_m']),float(rec['y_m']),
                         float(rec['yaw_rad']),car['length_m'],car['width_m'])
                ax.add_patch(Polygon(verts,facecolor='none',edgecolor='#d42121',lw=.7,alpha=.8))
        ax.scatter([float(episode['start_x_m'])],[float(episode['start_y_m'])],
                   c=['#22b15e'],marker='o',s=34,zorder=5)
        ax.scatter([float(episode['goal_x_m'])],[float(episode['goal_y_m'])],
                   c=['#e64452'],marker='x',s=52,zorder=5)
        ax.set_xlim(geom.x_min,geom.x_max);ax.set_ylim(geom.y_min,geom.y_max)
        ax.set_xlabel('Forward x (m)');ax.set_ylabel('Lateral y (m)');ax.set_title(label)
        ax.grid(alpha=.12)
    fig.suptitle(f"{episode['episode_id']} | {policy} | {stats['vehicle_failure_reason']} "
                 f"| point-safe={stats['point_safe_success']} | SAT-sweep={stats['exact_swept_hit']}",fontsize=10)
    fig.savefig(out,dpi=160)
    plt.close(fig)
