"""Withdraw local FFNs and LTH while keeping routing and window geometry fixed.

This training helper uses frozen operators of the source model. There are no
additional parameters in the deployed model, the optimizer or the EMA.
"""
import argparse
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from x4_sub200 import check,setup,ROOT
from x4_sub200_hybrid import load
from x4_sub200_transition import Transition
from x4_sub200_routes import apply_cluster,install

class Fade(Transition):
    def __init__(self,student,key):
        super().__init__(student,key)
        s=student.spec
        assert all(m in ('AA','XX') for m in self.modes)
        assert all(q in (0,1) for q in s['overlap'])
        assert all(a==b==48 for a,b,*_ in s['layers'])
        self.omitted=set(s.get('no_window_ffn',[]))
        self.routes=s['routes']
        self.reference.spec['routes']=list(self.routes)
        self.reference.spec['branches']=list(self.modes)
        install(self.reference)
        for j,(u,v) in enumerate(zip(student.core.feats,self.reference.core.feats),1):
            assert set(u.cust.state_dict())==set(v.cust.state_dict())
            if self.modes[j-1]=='XX':
                assert self.routes[j-1]==0 and j not in self.omitted|self.absent
                assert check(u.cust)==check(v.cust)==check(u.meda)==check(v.meda)==0
                continue
            for name,t in u.meda.state_dict().items():assert t.shape==v.meda.state_dict()[name].shape
            assert (j in self.omitted)==(check(u.meda.ffn)==0)

    def __call__(self,x,alpha):
        first=self.net.core.to_feat(x)
        u=first
        paths={}
        for j,(b,v,at) in enumerate(zip(self.net.core.feats,self.reference.core.feats,self.routes),1):
            if at:
                q,path=apply_cluster(u,b.cust,None if j==at else paths[at])
                if at==j:paths[at]=path
            else:q=u
            if j in self.absent:q=q+alpha*(v.meda.lth(q)-q)
            if j in self.omitted:
                m=b.meda
                # Only the frozen FFN contribution is scaled. Its input
                # always comes from the current student's local attention.
                def frozen(t,size,old=v.meda):
                    correction=alpha*old.ffn(old.norm2(t),size)
                    # Copy the skip's memory layout. This selects the same
                    # convolution algorithm as the final scalar-zero residual.
                    if t.stride(-1)!=1:correction=correction.transpose(1,2).contiguous().transpose(1,2)
                    return correction
                proxy=SimpleNamespace(norm1=m.norm1,norm2=lambda t:t,attn=m.attn,
                    lth=m.lth,overlap=m.overlap,ffn=frozen,partition=getattr(m,'partition','full'))
                z=m.forward.__func__(proxy,q,b.patch_size)
            else:z=b.meda(q,b.patch_size)
            if j-1 in self.difference:
                dw,db=self.difference[j-1]
                mid=F.conv2d(z,b.mid_conv.weight+alpha*dw,b.mid_conv.bias+alpha*db,padding=1)
            else:mid=b.mid_conv(z)
            u=mid+u
        return self.net.core.head(u+first)+F.interpolate(x,scale_factor=4.,mode='bilinear',align_corners=False)

def verify(key,device):
    student=load(ROOT/key,device)
    op=Fade(student,key)
    x=torch.rand(2,3,64,64,device=device)
    with torch.no_grad():
        start=op(x,torch.tensor(1.,device=device))
        end=op(x,torch.tensor(0.,device=device))
        old=op.reference.core(x)
        exact=student.core(x)
        assert torch.equal(end,exact)
        rms=float((start-old).square().mean().sqrt())
        assert rms<.01,rms
    for alpha in (0.,.5):
        student.zero_grad(set_to_none=True)
        out=op(x,torch.tensor(alpha,device=device))
        out.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in student.parameters())
        assert all(p.grad is None for p in op.reference.parameters())
        if not alpha:
            gradients=[p.grad.clone() for p in student.parameters()]
            student.zero_grad(set_to_none=True)
            student.core(x).square().mean().backward()
            for g,p in zip(gradients,student.parameters()):
                torch.testing.assert_close(g,p.grad,atol=5e-7,rtol=2e-5)
    print(key,check(student),'initial RMS',rms,'final output and gradients verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    setup()
    torch.set_num_threads(2)
    torch.manual_seed(36747)
    for k in a.keys:verify(k,a.device)
