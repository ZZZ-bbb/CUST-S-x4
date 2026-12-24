"""Training-only, continuous withdrawal of selected CUST operators.

A trained eight-block model supplies frozen operators at the first updates.
Only the smaller model is optimized. At coefficient zero the computation
reduces to the student's ordinary forward pass. Validation and serialization
always use the unmodified student, even early in training.
"""
import torch
from torch import nn
from torch.nn import functional as F
from x4_sub200 import CenterConv,check,ROOT
from x4_sub200_hybrid import load
from x4_sub200_windows import retarget
from x4_four_eval import tr,read

def config(key):
    path=ROOT/key
    cfg=read(path.parent/'config.json')
    visited=set()
    while cfg.get('operation')=='geometry':
        assert path not in visited and path.name=='initial.pt'
        visited.add(path)
        assert read(path.parent/'check.json')['sha']==tr.digest(path)
        path=ROOT/cfg['init']
        assert tr.digest(path)==cfg['source']
        cfg=read(path.parent/'config.json')
    assert 'sample' in cfg and path.name=='initial.pt'
    assert cfg['source']==tr.digest(ROOT/cfg['init'])
    assert all(s in ('AA','AX','XX','XA') for s in cfg['spec']['branches'])
    assert cfg['parameters']<200000
    return dict(source=cfg['init'],source_sha=cfg['source'],calibration=tr.digest(path.parent/'config.json'))

@torch.no_grad()
def expanded(layer):
    if isinstance(layer,nn.Conv2d):return layer.weight.detach(),layer.bias.detach()
    assert isinstance(layer,CenterConv)
    space=layer.reduce.weight.flatten(1)[:,:,None]*layer.space.weight.flatten(1)[:,None,:]
    weight=(layer.mix.weight.flatten(1)@space.flatten(1)).reshape(30,30,3,3)
    weight[:,:,1,1].add_(layer.center.weight.flatten(1))
    return weight,layer.center.bias

class Transition:
    def __init__(self,student,key):
        self.net=student
        spec=student.spec
        self.info=config(key)
        start=load(ROOT/key)
        assert spec==start.spec and check(student)==check(start)
        old=load(ROOT/self.info['source'])
        assert len(old.core.feats)==len(student.core.feats) and old.spec['head']==spec['head']
        earlier=set(old.spec.get('no_lth',[]))
        if 'branches' in old.spec:
            # A second compression stage can start from a routed student.
            assert old.spec['branches']==spec['branches'] and 'routes' in old.spec and 'routes' in spec
            assert old.spec['partition']==spec['partition']
            assert not old.spec.get('no_window_ffn') and not old.spec.get('halos') and not spec.get('halos')
            assert earlier<=set(spec.get('no_lth',[]))
        else:assert not earlier
        device=next(student.parameters()).device
        self.difference={}
        for idx,(u,v) in enumerate(zip(start.core.feats,old.core.feats)):
            if isinstance(u.mid_conv,nn.Conv2d):
                w,b=expanded(v.mid_conv)
                self.difference[idx]=((w-u.mid_conv.weight.detach()).detach().to(device),
                                      (b-u.mid_conv.bias.detach()).detach().to(device))
            else:
                assert all(torch.equal(v.mid_conv.state_dict()[k],x) for k,x in u.mid_conv.state_dict().items())
        self.reference=retarget(old,spec['windows'],spec['overlap'],spec['flank'],spec.get('partition')).requires_grad_(False).eval().to(device)
        self.modes=spec['branches']
        self.absent=set(spec.get('no_lth',[]))-earlier
        # No references are assigned to the student. All schedules and fixed
        # offsets are computed outside the model saved for inference.
        assert check(student)==check(start) and not any(p.requires_grad for p in self.reference.parameters())

    def __call__(self,x,alpha):
        first=self.net.core.to_feat(x)
        u=first
        for idx,(b,v,mode) in enumerate(zip(self.net.core.feats,self.reference.core.feats,self.modes)):
            p=b.patch_size
            if mode=='XX':
                original=v.meda(v.cust(u),p)
                z=u+alpha*(original-u)
            else:
                if mode[0]=='X':
                    q=u+alpha*(v.cust(u)-u)
                else:
                    q=b.cust(u)
                if mode[1]=='X':
                    z=q+alpha*(v.meda(q,p)-q)
                else:
                    if idx+1 in self.absent:q=q+alpha*(v.meda.lth(q)-q)
                    z=b.meda(q,p)
            if idx in self.difference:
                dw,db=self.difference[idx]
                mid=F.conv2d(z,b.mid_conv.weight+alpha*dw,b.mid_conv.bias+alpha*db,padding=1)
            else:
                mid=b.mid_conv(z)
            # Preserve the native order of operands and its channels-last layout.
            u=mid+u
        return self.net.core.head(u+first)+F.interpolate(x,scale_factor=4.,mode='bilinear',align_corners=False)

if __name__=='__main__':
    import argparse
    from x4_sub200 import setup
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+')
    a=p.parse_args()
    setup()
    for key in a.models:
        student=load(ROOT/key)
        op=Transition(student,key)
        x=torch.rand(2,3,64,64)
        with torch.no_grad():
            start=op(x,torch.tensor(1.))
            end=op(x,torch.tensor(0.))
            old=op.reference.core(x)
            exact=student.core(x)
            assert torch.equal(end,exact)
            # Tiny round-off errors upstream can affect discrete cluster labels.
            rms=float((start-old).square().mean().sqrt())
            assert rms<.015
        for alpha in (0.,.5):
            student.zero_grad(set_to_none=True)
            out=op(x,torch.tensor(alpha))
            out.square().mean().backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in student.parameters())
            assert all(p.grad is None for p in op.reference.parameters())
            if not alpha:
                gradients=[p.grad.clone() for p in student.parameters()]
                student.zero_grad(set_to_none=True)
                student.core(x).square().mean().backward()
                for g,p in zip(gradients,student.parameters()):
                    torch.testing.assert_close(g,p.grad,atol=5e-7,rtol=2e-5)
        print(key,'parameters',check(student),'initial teacher RMS',rms,'end and gradient verified',flush=True)
