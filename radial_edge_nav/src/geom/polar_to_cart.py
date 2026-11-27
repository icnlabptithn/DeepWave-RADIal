"""DeepWave public API: canonical manuscript projection (cell-centred)."""
from typing import Tuple, Union
import numpy as np
from radial_tiv.geometry import Geometry,project_occupancy


def polar_to_cartesian_resample(
    polar_grid: np.ndarray,
    r_max_m: float=103.0,
    fov_deg: float=89.6,
    theta_center_deg: float=0.0,
    x_limits_m: Tuple[float,float]=(0.,40.),
    y_limits_m: Tuple[float,float]=(-20.,20.),
    resolution_m: float=.2,
    outside_value: Union[float,int]=1.,
    method: str='bilinear',
):
    if abs(theta_center_deg)>1.e-9:
        raise ValueError('Paper coordinate convention fixes azimuth centre at 0 degrees')
    if float(outside_value) not in (0.,1.):
        raise ValueError('Outside value must be exactly occupied=1 or free=0')
    g=Geometry(r_max=r_max_m,theta_total_deg=fov_deg,
               x_min=x_limits_m[0],x_max=x_limits_m[1],
               y_min=y_limits_m[0],y_max=y_limits_m[1],resolution=resolution_m)
    arr,_=project_occupancy(polar_grid,g,method=method,
                             outside='occupied' if float(outside_value)==1. else 'free')
    xx,yy=g.axes()
    return arr,xx,yy
