"""Cost and compressibility probes on synthetic RGB and training data only."""
import argparse, time
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from x4_four_eval import setup,teacher,calibration,tr
from x4_compact import OUT,count
from x4_compact_speed import bench
ROOT=OUT.parent/'sub200'

@torch.inference_mode()
def run(a):
    setup()
    results={}
    m=teacher('cuda').eval()
    b=m.core.feats[1]
    def record(tag,f):
        r=bench(f,inner=a.inner,rounds=a.rounds)
        results[tag]=r
        print(tag,round(r['ms'],4),flush=True)
    for i in [0,1]:
        if i:m.to(memory_format=torch.channels_last)
        label='nhwc' if i else 'nchw'
        f=torch.channels_last if i else torch.contiguous_format
        h,w=180,320
        x=torch.randn((1,30,h,w),device='cuda').contiguous(memory_format=f)
        low=torch.rand((1,3,h,w),device='cuda').contiguous(memory_format=f)
        def profile(t,fn):record(label+'.'+t,fn)
        profile('total',lambda:m(low))
        profile('block',lambda:b(x))
        profile('cust',lambda:b.cust(x))
        profile('cust.attn',lambda:b.cust.attn(x))
        profile('meda',lambda:b.meda(x,22))
        profile('lth',lambda:b.meda.lth(x))
        profile('ffn',lambda:b.cust.ffn(x.flatten(2).transpose(1,2),(h,w)))
        profile('mid',lambda:b.mid_conv(x))
        up1,up2,ps,act=m.core.upconv1,m.core.upconv2,m.core.pixel_shuffle,m.core.lrelu
        profile('up',lambda:m.core.last_conv(act(ps(up2(act(ps(up1(x))))))))
        if i:
            for p in [12,16,18,20,22,24,26,28]:
                profile('meda'+str(p),lambda:b.meda(x,p))
            att=b.cust.attn
            t,_,_=att.window_group_partition(x)
            s=torch.einsum('b g w p c,b g k c->b g w p k',t,t.mean(3))
            profile('cana',lambda:att.cana(t,s))
            for flank in (16,8,0):
                att.flank=flank
                profile('cust'+str(flank),lambda:att(x))
    tr.atomic_json(ROOT/'profile.json',results)
    m=teacher('cuda')
    print('params one block',[(n,count(mod)) for n,mod in b.named_modules() if n.count('.')<=1])
    xs,_,_=calibration(48)
    data={}
    def hook(name):
        def f(mod,inputs,out):
            x=inputs[0]
            y=out
            def flatten(z):
                z=z.movedim(1,-1) if z.ndim==4 else z
                return z.reshape(-1,z.shape[-1])[::max(1,z.numel()//z.shape[-1]//4000)].contiguous()
            if name not in data:data[name]=[]
            data[name].append((flatten(x),flatten(y)))
        return f
    for k,layer in m.core.named_modules():
        if k.endswith(('mid_conv','upconv1','upconv2','last_conv','fc2')):
            layer.register_forward_hook(hook(k))
    for datax in xs.split(4):m.core(datax)
    summary={}
    def spectra(t):
        cov=t.T@t/t.shape[0]
        w=torch.linalg.eigvalsh(cov).flip(0).clamp_min_(0)
        return (w.cumsum(0)/w.sum()).cpu().tolist()
    for k,v in data.items():
        x,y=[torch.cat(t).double() for t in zip(*v)]
        layer=m.core.get_submodule(k)
        w=layer.weight.reshape(y.shape[-1],-1).double()
        spec={}
        for name,t in [('input',x-x.mean(0)),('out',y-y.mean(0)),('ws',w.T)]:
            vals=spectra(t)
            r=[np.searchsorted(vals,f)+1 for f in [.90,.95,.99,.999]]
            spec[name]=list(map(int,r))
        summary[k]=spec
        print(k,*spec.values())
    tr.atomic_json(ROOT/'profile_spectrum.json',summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rounds',default=7,type=int)
    p.add_argument('--inner',default=4,type=int)
    run(p.parse_args())
