"""Time alternative CUST implementations on synthetic tensors. No test access."""
from collections import defaultdict
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from torch import nn
from x4_sub200 import ROOT,load,setup,count,CenterConv
from x4_sub200_fast import Fast,tiled,shape,plain,project,kernels
from x4_four_eval import tr,teacher,SHA,stamp
from x4_compact_speed import bench

def reference_fast(device='cuda',ordered=False):
    m=teacher(device)
    b=m.core.feats[0].cust.attn
    m.spec=dict(group=b.group_size,flank=b.flank,windows=[z.patch_size for z in m.core.feats])
    assert count(m)==296013 and m.spec['windows']==[20,22,24,26]*2
    assert all(q.cust.attn.flank==b.flank for q in m.core.feats)
    return Parent(m,ordered)

class Parent(Fast):
    def decode(self,m,z):
        z=m.lrelu(m.pixel_shuffle(m.upconv1(z)))
        z=m.lrelu(m.pixel_shuffle(m.upconv2(z)))
        return m.last_conv(z)

@torch.no_grad()
def run(a):
    setup()
    m=load(ROOT/a.model,'cuda')
    fast=Fast(m)
    ref=reference_fast()
    cu=kernels(next(m.parameters()).device)
    data={}
    def timeit(label,fn,goal=None,inner=10):
        r=bench(fn,inner=inner,rounds=a.rounds)
        data[label]=r
        if goal is not None:
            y=fn()
            r['peak']=float((y-goal).abs().max())
            r['rms']=float((y-goal).square().mean().sqrt())
            assert r['rms']<.0001,(label,r)
        print(label,round(r['ms'],5),'ms',r.get('rms',''),flush=True)
        return fn()
    h,w=180,320
    b=m.core.feats[0]
    z=torch.randn(h*w,30,device='cuda')
    img=torch.rand(1,3,h,w,device='cuda')
    for c in (48,60,42):
        v=torch.randn(h*w,c,device='cuda')
        conv=nn.Conv2d(c,c,5,groups=c,padding=2,bias=False).cuda()
        def classic():
            buf=torch.empty_like(v)
            cu('ffn_dw',v.numel(),v,conv.weight,buf,h,w,c)
            return buf
        label='ffn'+str(c)
        base=timeit(label+'_torch',lambda:plain(conv(shape(v,h,w)))+v)
        timeit(label+'_old',classic,base)
        timeit(label+'_tiled',lambda:tiled(cu,v,conv,h,w,5),base)
    mid=b.mid_conv
    if isinstance(mid,CenterConv):
        x=project(z,mid.reduce)
        base=timeit('cp_space',lambda:plain(mid.space(shape(x,h,w))))
        timeit('cp_tiled',lambda:tiled(cu,x,mid.space,h,w,3),base)
        base=timeit('cp_whole',lambda:plain(mid(shape(z,h,w))))
        timeit('cp_mixed',lambda:fast.middle(z,mid,h,w),base)
        def merged():
            v=project(z,mid.reduce)
            u=tiled(cu,v,mid.space,h,w,3)
            return torch.addmm(project(z,mid.center),u,mid.mix.weight.flatten(1).T)
        timeit('cp_addmm',merged,base)
        def expanded():
            # Form one transient 3x3 operator from the factors on every call.
            # Nothing is cached across frames.
            k=(mid.mix.weight.flatten(1) @ (mid.reduce.weight.flatten(1)[:,:,None]*
                mid.space.weight.flatten(1)[:,None,:]).flatten(1)).view(30,30,3,3)
            k[:,:,1,1].add_(mid.center.weight.flatten(1))
            return plain(F.conv2d(shape(z,h,w),k,mid.center.bias,padding=1))
        timeit('cp_transient',expanded,base)
    v=ref(img)
    torch.testing.assert_close(v,ref(img),atol=0,rtol=0)
    diff=v-ref.net(img)
    print('baseline RMS',float(diff.square().mean().sqrt()),'vs',float(v.square().mean().sqrt()))
    assert float(diff.square().mean().sqrt())<.01
    timeit('parent_fast',lambda:ref(img),inner=2)
    timeit('candidate_fast',lambda:fast(img),inner=2)
    timeit('cluster',lambda:fast.cluster(cu,z,b.cust,h,w))
    for d in (8,0):
        b.cust.attn.flank=d
        timeit('cluster'+str(d),lambda:fast.cluster(cu,z,b.cust,h,w))
    for w0 in [12,14,16,18,20,22,24,26]:
        zz=z[:,:29].contiguous()
        timeit('meda'+str(w0),lambda:fast.windows(cu,z,zz,b.meda,h,w,w0))
    b.cust.attn.flank=m.spec['flank']
    for blk in m.core.feats:blk.cust.attn.flank=0
    for sz in [12,16]:
        for blk in m.core.feats:blk.patch_size=sz
        timeit('smaller_all'+str(sz),lambda:fast(img),inner=2)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(path=a.model,sha=tr.digest(ROOT/a.model),parent=SHA,when=stamp(),times=data))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--rounds',type=int,default=5)
    run(p.parse_args())
