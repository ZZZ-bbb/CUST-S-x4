"""Smoothly retire one residual block while training a seven-block x4 network.

A frozen, unregistered source is used during the transition only. At the
endpoint the seven trainable blocks execute the normal forward and every
weight in both the EMA and the saved state is a deployable parameter.
"""
from types import SimpleNamespace
import argparse,torch
from torch.nn import functional as F
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import load
from x4_sub200_windows import retarget
from x4_sub200_transition import config,expanded
from x4_sub200_routes import apply_cluster
from x4_four_eval import read,tr


class Retire:
    def __init__(self,student,key):
        self.net=student
        src=ROOT/key
        info=config(key)
        cfg=read(src.parent/'config.json')
        assert cfg['operation']=='collapse' and tr.digest(src)==read(src.parent/'check.json')['sha']
        old=load(ROOT/info['source'])
        origin=load(src)
        spec=student.spec
        assert spec==cfg['spec']==origin.spec
        assert len(spec['layers'])==7 and len(old.core.feats)==8
        assert check(student)==check(origin)==cfg['parameters']<200000
        device=next(student.parameters()).device
        self.ref=retarget(old,None,routes=cfg['source_routes']).requires_grad_(False).eval().to(device)
        self.skip=cfg['placement']['skip']
        self.order=cfg['order']
        assert self.order==[j for j in range(1,9) if j!=self.skip]
        self.routes=self.ref.spec['routes']
        assert self.skip not in self.routes
        assert spec['routes']==[self.order.index(self.routes[j-1])+1 for j in self.order]
        assert not old.spec.get('halos') and not spec.get('halos')
        assert old.spec['head']==spec['head'] and set(spec['branches'])=={'AA'}
        for name in ('windows','overlap','partition'):
            assert spec[name]==[old.spec[name][j-1] for j in self.order]
        self.removed={self.order[i-1] for i in spec['no_lth']}-set(old.spec['no_lth'])
        self.omitted={self.order[i-1] for i in spec['no_window_ffn']}
        assert self.removed==set(map(int,cfg['placement']['removed']))
        assert self.omitted==set(map(int,cfg['placement']['ffn']))
        self.offset={}
        for index,j in enumerate(self.order):
            v=old.core.feats[j-1]
            b=origin.core.feats[index]
            assert list(b.cust.state_dict())==list(v.cust.state_dict())
            assert all(torch.equal(x,v.meda.state_dict()[k]) for k,x in b.meda.state_dict().items())
            with torch.no_grad():
                w,bias=expanded(v.mid_conv)
                self.offset[j]=((w-b.mid_conv.weight).to(device),(bias-b.mid_conv.bias).to(device))
        assert not any(p.requires_grad for p in self.ref.parameters())
        assert {id(p) for p in student.parameters()}.isdisjoint(id(p) for p in self.ref.parameters())

    def __call__(self,x,alpha):
        stem=self.net.core.to_feat(x)
        z=stem
        paths={}
        for j,(v,at) in enumerate(zip(self.ref.core.feats,self.routes),1):
            retired=j==self.skip
            b=v if retired else self.net.core.feats[self.order.index(j)]
            u,track=apply_cluster(z,b.cust,None if j==at else paths[at])
            if at==j:paths[at]=track
            if retired:
                z=z+alpha*v.mid_conv(v.meda(u,v.patch_size))
                continue
            if j in self.removed:u=u+alpha*(v.meda.lth(u)-u)
            if j in self.omitted:
                m=b.meda
                def branch(t,size,old=v.meda):
                    a=alpha*old.ffn(old.norm2(t),size)
                    if t.stride(-1)!=1:a=a.transpose(1,2).contiguous().transpose(1,2)
                    return a
                stub=SimpleNamespace(norm1=m.norm1,norm2=lambda t:t,attn=m.attn,lth=m.lth,
                                     overlap=m.overlap,ffn=branch,partition=getattr(m,'partition','full'))
                act=m.forward.__func__(stub,u,b.patch_size)
            else:act=b.meda(u,b.patch_size)
            dw,db=self.offset[j]
            z=F.conv2d(act,b.mid_conv.weight+alpha*dw,b.mid_conv.bias+alpha*db,padding=1)+z
        return self.net.core.head(z+stem)+F.interpolate(x,scale_factor=4.,mode='bilinear',align_corners=False)

def verify(key,device):
    net=load(ROOT/key,device).train()
    student=Retire(net,key)
    x=torch.rand(2,3,64,64,device=device)
    with torch.no_grad():
        first=student(x,x.new_tensor(1.))
        last=student(x,x.new_tensor(0.))
        rms=float((first-student.ref.core(x)).square().mean().sqrt())
        assert rms<.01,rms
        assert torch.equal(last,net.core(x))
    for a in (0.,.5):
        net.zero_grad(set_to_none=True)
        out=student(x,x.new_tensor(a))
        out.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        assert all(p.grad is None for p in student.ref.parameters())
        if not a:
            grads=[p.grad.detach().clone() for p in net.parameters()]
            net.zero_grad(set_to_none=True)
            net.core(x).square().mean().backward()
            for p,g in zip(net.parameters(),grads):
                torch.testing.assert_close(p.grad,g,atol=5.e-7,rtol=2.e-5)
    print(key,check(net),'initial RMS',rms,'final output + gradients checked',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    p.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    a=p.parse_args()
    setup()
    torch.set_num_threads(2)
    torch.manual_seed(130209)
    for key in a.keys:verify(key,a.device)
