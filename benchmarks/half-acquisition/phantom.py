"""Analytic chords through a porous cylinder. Lengths in detector pixels, pitch in µm."""
import numpy as np
import tomojax as tj


def inclusions(n):
    rng = np.random.default_rng(9823)
    disks = [(0., 0., .48, .9), (-.07, .025, .12, .25), (.07, -.13, .10, .25)]
    for _ in range(190):
        r = rng.uniform(.004, .041)
        x, y = rng.uniform(-.46, .46, 2)
        if np.hypot(x, y) + r < .475:
            disks.append((x, y, r, rng.choice([-.35, -.22, .31])))
    disks.extend([(.001, .002, .004, -.5), (-.008, -.008, .003, .3)])
    return [(x*n, y*n, r*n, v) for x, y, r, v in disks]


def sinogram(n, nu, center, angles, photons=None, seed=7):
    rad = np.deg2rad(angles)
    p = np.zeros((len(rad), nu), np.float32)
    for x, y, r, v in inclusions(n):
        middle = x*np.cos(rad) - y*np.sin(rad) + (nu-1)/2 - center
        # Build only this disk's illuminated columns and exact continuous chord lengths.
        for start in range(0, len(rad), 128):
            sel = slice(start, start+128)
            m = middle[sel, None]
            cols = np.floor(m).astype(int) + np.arange(-int(r)-1, int(r)+3)
            chord = np.sqrt(np.maximum(0., r*r-(cols-m)**2)) * (2*v/n)
            valid = (cols >= 0) & (cols < nu)
            a,b = np.where(valid)
            p[a+start, cols[a,b]] += chord[a,b]
    if photons:
        rng = np.random.default_rng(seed)
        p = -np.log(np.maximum(1, rng.poisson(photons*np.exp(-p)))/photons).astype(np.float32)
    return p[:,None,:]


def truth(n, pitch=.54):
    coord = np.arange(n) - (n-1)/2
    out = np.zeros((n,n),np.float32)
    for x,y,r,v in inclusions(n):
        ix = np.flatnonzero(abs(coord-x)<=r+.5)
        iy = np.flatnonzero(abs(coord-y)<=r+.5)
        # 4 x 4 area average of the analytic attenuation in each voxel.
        for a in (-.375,-.125,.125,.375):
            for b in (-.375,-.125,.125,.375):
                inside = (coord[ix]+a-x)**2 + (coord[iy,None]+b-y)**2 <= r*r
                out[np.ix_(iy,ix)] += inside * (v/(16*n*pitch))
    return out


def scan(p,n,center,angles,pitch=.54):
    g=tj.Grid(n,n,p.shape[1],pitch,pitch,pitch)
    d=tj.Detector(p.shape[-1],p.shape[1],pitch,pitch,center=(center*pitch,0.))
    return tj.Scan(p,tj.ParallelGeometry(g,d,angles))


def metrics(volume, target, overlap):
    n=len(target)
    coord=np.arange(n)-(n-1)/2
    radius=np.hypot(coord[:,None],coord)
    regions={'field':radius<.49*n, 'inner':radius<n/4, 'outer':(radius>=n/4)&(radius<.49*n),
             'join':radius<max(2,overlap/2), 'rim':(radius>=.45*n)&(radius<.49*n)}
    return {k:float(np.linalg.norm((volume-target)[m])/np.linalg.norm(target[m])) for k,m in regions.items()}
