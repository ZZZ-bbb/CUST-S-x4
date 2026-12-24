"""Check the sparse routing of the student against the original per-layer operator."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import copy,tempfile
from pathlib import Path
import torch
from torch.nn import functional as F
from x4_sub200 import ROOT,setup,check,export
from x4_sub200_hybrid import load
from x4_sub200_windows import retarget
from x4_sub200_routes import plan
from x4_sub200_cost import count_ops

def reference(model,img):
    net=model.core
    first=net.to_feat(img)
    u=first
    cache={}
    for j,(b,at) in enumerate(zip(net.feats,plan(model.spec)),1):
        if at==0:v=b.cust(u)
        else:
            c=b.cust
            a=c.attn
            r=u+c.pe(u)
            data=c.norm1(r)
            grouped,ph,pw=a.window_group_partition(data)
            if at==j:
                with torch.no_grad():
                    cache[j]=torch.einsum('b g w p c, b g k c -> b g w p k',grouped,grouped.mean(dim=3))
            joined=a.cana(grouped,cache[at])
            z=r+a.window_group_reverse(joined,data.shape,(ph,pw))
            correction=c.ffn(c.norm2(z).flatten(2).transpose(1,2),z.shape[-2:])
            v=z+correction.transpose(1,2).reshape_as(z)
        u=b.mid_conv(b.meda(v,b.patch_size))+u
    # The left operand sets the output memory layout used by the decoder.
    rgb=net.head(u+first)+F.interpolate(img,scale_factor=4.,mode='bilinear',align_corners=False)
    small=F.interpolate(rgb.clamp(0,1),scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
    return rgb+F.interpolate((img-small).clamp(-.5/255,.5/255),scale_factor=4.,mode='bicubic',align_corners=False)

def run():
    setup()
    torch.set_num_threads(2)
    torch.manual_seed(73113)
    for key,ids in [('e2wl21','111444'),('hybl','11144077'),('hybi','11111111'),('sqh','11144477')]:
        model=load(ROOT/key/'initial.pt')
        m=retarget(model,None,routes=ids)
        assert check(m)==check(model)<200000
        other=copy.deepcopy(m)
        for n,h,w in [(1,64,64),(2,69,87),(1,69,87),(1,49,178)]:
            x=torch.rand(n,3,h,w)
            with torch.no_grad():
                actual=m(x)
                truth=reference(m,x)
                torch.testing.assert_close(actual,truth,atol=1.e-6,rtol=1.e-6)
                assert torch.equal(other(x),actual)
                m(x.flip(-1))
                assert torch.equal(m(x),actual)
        z=torch.rand(2,3,47,52)
        m.train().requires_grad_(True)
        output=m(z)
        output.square().mean().backward()
        grad=[p.grad.detach().clone() for p in m.parameters()]
        m.zero_grad(set_to_none=True)
        trial=reference(m,z)
        trial.square().mean().backward()
        delta=(output.detach()-trial.detach()).abs()
        diff=torch.cat([(a-p.grad).flatten() for a,p in zip(grad,m.parameters())])
        print('check',key,'max delta',float(delta.max()),'gradient norm error',float(diff.norm()/torch.cat([g.flatten() for g in grad]).norm()),flush=True)
        torch.testing.assert_close(output,trial,atol=1.e-6,rtol=1.e-6)
        for a,p in zip(grad,m.parameters()):torch.testing.assert_close(p.grad,a,atol=1.e-6,rtol=1.e-4)
        m.eval()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'net.pt'
            export(m,path)
            saved=load(path)
            assert saved.spec==m.spec
            assert all(torch.equal(w,saved.state_dict()[k]) for k,w in model.state_dict().items())
            with torch.no_grad():assert torch.equal(m(z),saved(z))
        before=count_ops(model,180,320)
        after=count_ops(m,180,320)
        assert before['mac']-after['mac']==sum(int(at)!=0 and int(at)!=j for j,at in enumerate(ids,1))*192*320*64*30
        print(key,ids,check(m),'gradients, grouping, round trip, MACs and no state across frames passed',flush=True)

if __name__=='__main__':run()
