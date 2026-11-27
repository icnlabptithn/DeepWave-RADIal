"""Deterministic polar -> Cartesian occupancy projection for the 2026 manuscript.

Coordinate system: x forward, y lateral, theta = atan2(y,x). Array
indices are (row=y, col=x). A polar map is (range, azimuth), with
ranges increasing with row and azimuth increasing with column.

IMPORTANT: This is a declared, testable convention, not evidence of the
(unavailable) original training / experiment geometry. Validate orientation
of the real RADIal labels and checkpoint prior to publishing results.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Geometry:
    r_max: float = 103.0
    theta_total_deg: float = 89.6
    x_min: float = 0.0
    x_max: float = 40.0
    y_min: float = -20.0
    y_max: float = 20.0
    resolution: float = 0.2

    def axes(self):
        # Cell-centred 200 x 200 lattice at 0.2m over [0,40] x [-20,20];
        # this matches the DeepWave polar_to_cartesian_resample convention.
        nx = int(round((self.x_max - self.x_min) / self.resolution))
        ny = int(round((self.y_max - self.y_min) / self.resolution))
        if not (np.isclose(nx*self.resolution,self.x_max-self.x_min) and
                np.isclose(ny*self.resolution,self.y_max-self.y_min)):
            raise ValueError('Cartesian extents must be integer multiples of resolution')
        x = self.x_min + self.resolution * (np.arange(nx, dtype=np.float64) + .5)
        y = self.y_min + self.resolution * (np.arange(ny, dtype=np.float64) + .5)
        return x, y

    def coords(self):
        x, y = self.axes()
        return np.meshgrid(x, y, indexing='xy')

    def to_cell(self, x_m, y_m):
        xs, ys = self.axes()
        col = int(np.floor((x_m - self.x_min) / self.resolution))
        row = int(np.floor((y_m - self.y_min) / self.resolution))
        return int(np.clip(row, 0, len(ys)-1)), int(np.clip(col, 0, len(xs)-1))

    def from_cell(self, row, col):
        return (self.x_min + (col + .5) * self.resolution,
                self.y_min + (row + .5) * self.resolution)


def _sample(polar, x, y, geom, method, out_value):
    polar = np.asarray(polar, dtype=np.float32)
    if polar.ndim != 2:
        raise ValueError(f'Expected 2-D polar occupancy map, got {polar.shape}')
    if not np.isfinite(polar).all() or (polar.min() < 0) or (polar.max() > 1):
        raise ValueError('Polar occupancy must contain finite values in [0, 1]')
    h, w = polar.shape
    if h < 2 or w < 2:
        raise ValueError('Polar grid must have at least two rows and columns')
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    theta_max = np.deg2rad(geom.theta_total_deg / 2.)
    visible = (r <= geom.r_max + 1.e-10) & (np.abs(theta) <= theta_max + 1.e-10)
    # Original DeepWave uses centres of polar range/azimuth bins.
    # Correct its boundary bug: clip interpolation indices INSIDE the valid
    # FOV, rather than marking sensed edge cells as unobserved.
    fr = np.clip(r / geom.r_max * h - 0.5, 0, h - 1)
    fa = np.clip((theta / theta_max + 1.0) * 0.5 * w - 0.5, 0, w - 1)
    if method == 'nearest':
        value = polar[np.rint(fr).astype(int), np.rint(fa).astype(int)]
    elif method == 'bilinear':
        r0, a0 = np.floor(fr).astype(int), np.floor(fa).astype(int)
        r1, a1 = np.minimum(r0 + 1, h - 1), np.minimum(a0 + 1, w - 1)
        dr, da = fr - r0, fa - a0
        value = ((1.-dr)*(1.-da)*polar[r0,a0] +
                 dr*(1.-da)*polar[r1,a0] +
                 (1.-dr)*da*polar[r0,a1] + dr*da*polar[r1,a1])
    else:
        raise ValueError(f'Unknown sample method: {method}')
    return np.where(visible, value, float(out_value)).astype(np.float32), visible


def project_occupancy(polar_occ, geom: Geometry, method='bilinear',
                      outside='occupied'):
    """Project an occupancy-probability map; returns (map, visible_center_mask).

    nearest: nearest polar sample (ablation)
    bilinear: manuscript sampling (main)
    conservative5: maximum occupancy over cell center + 4 cell corners;
      unobserved corners count as occupied (footprint-conservative ablation).

    The out-of-coverage 'free' policy is an explicitly unsafe ablation only.
    """
    if outside not in ('occupied', 'free'):
        raise ValueError('outside must be occupied or free')
    p_out = 1.0 if outside == 'occupied' else 0.0
    x, y = geom.coords()
    if method == 'max_overlap_bound':
        return project_max_overlap_bound(polar_occ, geom, outside)
    if method != 'conservative5':
        return _sample(polar_occ, x, y, geom, method, p_out)
    center, mask = _sample(polar_occ, x, y, geom, 'bilinear', p_out)
    parts = [center]
    for dx in (-.5, .5):
        for dy in (-.5, .5):
            point, _ = _sample(polar_occ, x + dx*geom.resolution,
                               y + dy*geom.resolution, geom, 'bilinear', p_out)
            parts.append(point)
    return np.maximum.reduce(parts), mask


def project_max_overlap_bound(polar_occ, geom: Geometry, outside='occupied'):
    """Conservative polar-bin *bounding-box* aggregation, not exact cell overlap.

    For each square Cartesian cell, enclose its footprint by an interval in
    (range, azimuth). Take the maximum occupancy over all polar bins whose
    closed rectangular polar-bin footprints intersect that enclosing interval.
    This is a SUPerset of geometrically intersected bins and therefore
    cannot miss an occupied polar bin intersected by the Cartesian cell,
    assuming piecewise-constant occupancy inside polar bins. It may overblock.
    The output is also upper-enveloped by bilinear interpolation.
    Any Cartesian footprint partly outside the radar FoV is assigned 1 when
    outside='occupied'. This does NOT certify physical collision-free motion.
    """
    polar=np.asarray(polar_occ,dtype=np.float32)
    if polar.ndim!=2 or min(polar.shape)<2 or not np.isfinite(polar).all() or np.min(polar)<0 or np.max(polar)>1:
        raise ValueError('Invalid polar occupancy')
    h,w=polar.shape; x,y=geom.coords();half=geom.resolution/2.
    xlo,xhi=x-half,x+half;ylo,yhi=y-half,y+half
    corners_r=[];corners_a=[]
    for xx in (xlo,xhi):
        for yy in (ylo,yhi):
            corners_r.append(np.hypot(xx,yy))
            corners_a.append(np.arctan2(yy,xx))
    rmax=np.maximum.reduce(corners_r)
    # Minimum Euclidean distance to axis-aligned square.
    dx=np.where(xlo>0,xlo,np.where(xhi<0,-xhi,0))
    dy=np.where(ylo>0,ylo,np.where(yhi<0,-yhi,0))
    rmin=np.hypot(dx,dy)
    amin=np.minimum.reduce(corners_a);amax=np.maximum.reduce(corners_a)
    theta_max=np.deg2rad(geom.theta_total_deg/2.)
    cx,cy=geom.coords()
    seen=(np.hypot(cx,cy)<=geom.r_max+1e-10)&(np.abs(np.arctan2(cy,cx))<=theta_max+1e-10)
    fully=(rmax<=geom.r_max+1e-10)&(amin>=-theta_max-1e-10)&(amax<=theta_max+1e-10)
    overlap=(rmin<=geom.r_max)&(amax>=-theta_max)&(amin<=theta_max)
    o=np.full(x.shape,1. if outside=='occupied' else 0.,dtype=np.float32)
    # Row/column intervals include closed bin-edge intersections; overestimation
    # on a bin boundary is intentional for this conservative raster baseline.
    R0=np.clip(np.floor(rmin/geom.r_max*h).astype(int),0,h-1)
    R1=np.clip(np.floor(rmax/geom.r_max*h).astype(int),0,h-1)
    A0=np.clip(np.floor((amin+theta_max)/(2*theta_max)*w).astype(int),0,w-1)
    A1=np.clip(np.floor((amax+theta_max)/(2*theta_max)*w).astype(int),0,w-1)
    for row,col in zip(*np.where(overlap)):
        if outside=='occupied' and not fully[row,col]:
            continue
        value=float(np.max(polar[R0[row,col]:R1[row,col]+1, A0[row,col]:A1[row,col]+1]))
        o[row,col]=value
    # Envelope both the intersecting-bin estimate and the bilinear map, so
    # this comparator cannot label a bilinear-occupied cell as free.
    bilinear,_=_sample(polar,cx,cy,geom,'bilinear',1. if outside=='occupied' else 0.)
    return np.maximum(o,bilinear),seen
