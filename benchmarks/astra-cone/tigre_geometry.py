"""Map the calibrated Walnut1 detector frame into TIGRE's ZYZ gantry rotation."""

import numpy as np
import tigre
from scipy.spatial.transform import Rotation


def convert(vectors, shape, n, voxel=1.0):
    source, center, u, v = np.hsplit(vectors, 4)
    du, dv = [np.linalg.norm(a, axis=1) for a in (u, v)]
    u, v = u / du[:, None], v / dv[:, None]
    normal = np.cross(u, v)
    delta = source - center
    g = tigre.geometry_default(nVoxel=np.full(3, n))
    g.dVoxel = np.full(3, float(voxel))
    g.sVoxel = g.nVoxel * g.dVoxel
    g.nDetector = np.array(shape)
    g.dDetector = np.array([dv.mean(), du.mean()])
    g.sDetector = g.dDetector * g.nDetector
    g.DSO = (source * normal).sum(axis=1)
    g.DSD = (delta * normal).sum(axis=1)
    g.offOrigin = (normal * g.DSO[:, None] - source)[:, ::-1].copy()
    g.offDetector = np.column_stack([(-delta * v).sum(axis=1), (-delta * u).sum(axis=1)])
    angles = Rotation.from_matrix(np.stack([normal, u, v], axis=2)).as_euler("ZYZ")
    return g, angles
