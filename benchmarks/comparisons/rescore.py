"""Score saved alignment poses against the twin truth with whichever bench/ is on PYTHONPATH.

    rescore.py KIND VIEWS ROWS COLS POSES.npy...
"""
import sys
import numpy as np
import tomojax as tj
import twin
from fit_alignment import scan_rays, score
import fit_alignment

kind, dims = sys.argv[1], tuple(int(v) for v in sys.argv[2:5])
nominal, truth = twin.trajectory(kind, dims)
dummy = np.broadcast_to(np.float32(0), dims)
scan = tj.Scan(dummy, nominal)
print("bench:", fit_alignment.__file__)
print("declared", score(scan_rays(scan), truth)[:2])
for p in sys.argv[5:]:
    poses = np.load(p)
    print(p.split("/")[-2], score(scan_rays(scan.with_poses(poses)), truth)[:2], flush=True)
