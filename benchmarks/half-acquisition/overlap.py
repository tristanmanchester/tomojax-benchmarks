"""Estimate unknown axes from a native detector row as overlap and photon fluence change."""
import argparse,json
from pathlib import Path
import numpy as np
import tomojax as tj
from phantom import scan,sinogram
p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
out=p.parse_args().folder
angles=np.arange(6000,dtype=float)*.06
w=2560
# All crops are physically sampled at the same subpixel phase.
wide=sinogram(4992,5120,.25,angles)
records=[]
for overlap in (4,8,16,32,64,128,256,512):
    start=2560-overlap//2
    target=1280-overlap/2+.25
    bare=wide[:,:,start:start+w]
    for photons in (0,8192,65535):
        errors=[]
        for seed in ([0] if photons==0 else [17,29,43]):
            rng=np.random.default_rng(seed)
            y=bare if not photons else -np.log(np.maximum(1,rng.poisson(photons*np.exp(-bare)))/photons).astype('f4')
            fit=tj.align(scan(y,4992,0,angles),fit='center')
            errors.append(fit.scan.detector.center[0]/.54-target)
        records.append(dict(overlap=overlap-.5,photons=photons,errors=errors))
        print(records[-1],flush=True)
        (out/'overlap.json').write_text(json.dumps(records,indent=2))
