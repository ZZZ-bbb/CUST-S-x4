"""Paired batch-one inference benchmarks, with the same implementations as x4 scoring."""
import sys
import time
from pathlib import Path
from functools import partial
import torch
import numpy as np
import x4_external_ref as ext
import x4_sst_encoder as sst
import x4_benchmark_man as man
import x4_benchmark_graphene as graphene
from x4_cust_dino import network, SHA as EMA_HASH
from x4_sub200_speed import choose, setup, tr, stamp, real_inputs, SHA
from x4_sota_data import read, sha, REF, SEEDS, PLAN, ROOT, verify

DEST = ROOT/'reports/sota/speed'
N = 15

def build_models():
    nets, data = {}, {}
    def add(key, name, model, digest, backend='PyTorch',seed=0, fn=None):
        model.eval()
        nets[key] = model if fn is None else fn
        data[key] = dict(name=name, params=sum(p.numel() for p in model.parameters()),
                         backend=backend, seed=seed, weights=digest)
    for seed in PLAN:
        f = SEEDS/f's{seed}/ptv1357/initial.pt'
        digest = sha(f)
        verify(digest==read(f.parents[1]/'result.json')['weights_sha'],'S checkpoint')
        for mode in ('fast','torch'):
            add(f'{mode}-{seed}','CUST-S',choose(f,mode),digest,
                'CUDA' if mode=='fast' else 'PyTorch',seed)
    add('parent_fast','CUST-296K',choose(None,'parent_fast'),SHA,'CUDA')
    add('parent','CUST-296K',choose(None,'parent'),SHA)
    add('EMA','CUST-Small EMA',network(),EMA_HASH)
    add('MAN','MAN-tiny',man.model().cuda(),man.WEIGHTS)
    for k in ext.WEIGHTS:
        w = ext.load(k,'cuda')
        data[k] = dict(name='RLFN-cut' if k=='RLFN' else k,params=sum(v.numel() for v in w.values()),
                       backend='PyTorch',seed=0,weights=ext.WEIGHTS[k][2])
        nets[k] = partial(ext.infer,k,w)
    src = graphene.SRC
    verify(all(sha(src/k)==v for k,v in graphene.CHECK.items()),'Graphene files')
    sys.path.insert(0,str(src))
    from models import build
    verify(Path(build.__file__).resolve()==src/'models/build.py','Graphene implementation')
    cfg=build.read_config(src/'configs/graphene-lightweight_x4.json')
    graph=build.build_model(cfg,src/'graphene-lightweight_x4.pth').eval().cuda()
    def padded(x):
        return graph(graphene.flip_pad(x,cfg['model']['window_size']))[...,:4*x.shape[-2],:4*x.shape[-1]]
    add('Graphene','Graphene-light',graph,graphene.CHECK['graphene-lightweight_x4.pth'],fn=padded)
    add('SST','SST-XL+',sst.load_teacher(),sst.SHA,'PyTorch BF16 attention')
    return nets,data

@torch.no_grad()
def main():
    setup()
    verify(torch.cuda.is_available() and not torch.backends.cudnn.allow_tf32 and
           not torch.backends.cuda.matmul.allow_tf32,'FP32 GPU')
    DEST.mkdir(exist_ok=True,parents=True)
    verify(not (DEST/'timings.csv').exists(),'Choose an empty output directory for a new run')
    archive = read(REF/'timing.json')
    photos = real_inputs(N)
    ids = [p['id'] for p in photos]
    verify(archive['validation']==sha(tr.MAN/'valid_x4.csv') and archive['real_frames'][:N]==ids,'Timing inputs')
    print(stamp(),'Loading model weights',flush=True)
    nets,data = build_models()
    proc = dict(start=stamp(),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),batch=1,tf32=False,
                validation=archive['validation'],script=sha(Path(__file__)),frames=ids,models=data,
                precision='FP32 except BF16 attention in SST-XL+',random_order_seed=2304,
                method='DIV2K validation center crops on GPU. For each output size warm each model twice. '
                'On each frame interleave all models in random order. One warm-up then one timed forward '
                'per model using CUDA events. No disk IO, transfers, encoding or ensemble.')
    print('Model count',len(nets),proc['device'],flush=True)
    rng=np.random.default_rng(2304)
    images=[tr.get_pair(r,False)[0] for r in photos]
    timings=[]
    clock=time.monotonic()
    for h,w in [(180,320),(270,480)]:
        batch=[]
        for a in images:
            i,j=(a.shape[0]-h)//2,(a.shape[1]-w)//2
            x=torch.from_numpy(a[i:i+h,j:j+w].copy()).to('cuda').permute(2,0,1)[None].float().div_(255)
            batch.append(x)
        for key,fn in nets.items():
            fn(batch[0])
            z=fn(batch[0])
            verify(z.shape==(1,3,4*h,4*w) and z.dtype==torch.float32 and torch.isfinite(z).all(),key)
        torch.cuda.synchronize()
        print(stamp(),h*4,'warm-up completed',flush=True)
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        for idx,(frame,x) in enumerate(zip(ids,batch),1):
            for rank,key in enumerate(rng.permutation(list(nets)).tolist(),1):
                fn=nets[key]
                fn(x)
                torch.cuda.synchronize()
                start.record()
                z=fn(x)
                end.record()
                end.synchronize()
                ms=float(start.elapsed_time(end))
                verify(ms>0 and torch.isfinite(z).all(),key)
                timings.append(dict(output=f'{h*4}p',frame=frame,order=rank,key=key,ms=ms))
            print(h*4,idx,'/',N,frame,'elapsed',round(time.monotonic()-clock,2),flush=True)
    tr.write_rows(DEST/'timings.csv',timings)
    proc.update(finished=stamp(),timings_sha=sha(DEST/'timings.csv'))
    tr.atomic_json(DEST/'protocol.json',proc)
    print('verified timing rows',len(timings),flush=True)

if __name__=='__main__':
    main()
