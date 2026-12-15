"""Native DIAD-like slice with independent Poisson exposures, both sampling geometries."""
import argparse,json,time
from pathlib import Path
import numpy as np
import tomojax as tj
from tomojax.recon import FourierConfig
from phantom import scan, sinogram, truth, metrics

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder',type=Path)
parser.add_argument('mode',choices=['simulate','reconstruct'])
args=parser.parse_args()
root=args.folder
n,nu,ov,nviews=4992,2560,128,6000
configs=[('double',2*nu,0,np.arange(nviews//2)*360/nviews),('half',nu,(nu-ov)/2,np.arange(nviews)*360/nviews)]
if args.mode=='simulate':
    np.save(root/'truth.npy',truth(n))
    for i,(name,width,center,a) in enumerate(configs):
        np.save(root/(name+'-p.npy'),sinogram(n,width,center,a,65535,seed=15+i))
else:
    metrics_out={}
    target=np.load(root/'truth.npy')
    for name,width,center,a in configs:
        p=np.load(root/(name+'-p.npy'))
        s=scan(p,n,center,a)
        start=time.monotonic()
        rec=tj.reconstruct(s,'fourier',config=FourierConfig(filter='hann', backend='cupy'))
        v=np.asarray(rec.volume)[0]
        np.save(root/(name+'.npy'),v)
        metrics_out[name]=metrics(v,target,ov)
        metrics_out[name]['seconds']=time.monotonic()-start
        print(name,metrics_out[name],flush=True)
    metrics_out['vs_double']=metrics(v,np.load(root/'double.npy'),ov)
    (root/'native.json').write_text(json.dumps(metrics_out,indent=2))
