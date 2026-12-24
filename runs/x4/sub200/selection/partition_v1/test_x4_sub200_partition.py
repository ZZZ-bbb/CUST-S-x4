"""Confirm that every partition matches masked dense attention, forward and backward."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import torch
from torch.nn import functional as F
from x4_sub200 import setup,build,settings
from x4_sub200_windows import retarget
from x4_sub200_partition import PARTS,ordering,permutation,column_layout,local
from x4_sub200_fast import geometry
from cust_windows import indices

def dense(m,x,p):
    n,c,h,w=x.shape
    src,nh,nw,first,more,scale=indices(h,w,p-m.overlap,p,x.device)
    seq=m.lth(x).flatten(2).transpose(1,2)
    a=m.attn
    norm=m.norm1(seq)
    feat=a.qkv(norm)[:,src].reshape(n*nh*nw,p*p,-1)
    h1,q,k,v=a.split_features(feat)
    pos=a.pe(h1.transpose(1,2).reshape(-1,c,p,p)).flatten(2).transpose(1,2)
    parts,idx,inv=ordering(p,m.partition)
    label=torch.tensor(inv)//(p*p//parts)
    mask=label[:,None]!=label[None,:]
    attn=(q@k.transpose(1,2)*a.scale).masked_fill(mask,-torch.inf).softmax(-1)
    z=(a.restore_values(attn@v)+pos).reshape(n,-1,c)
    avg=torch.zeros_like(seq).index_add_(1,src,z)
    vals=seq+a.proj(avg*(a.act(a.gate(norm))*scale.reshape(1,h*w,1)))
    return (m.ffn(m.norm2(vals),(h,w))+vals).transpose(1,2).reshape_as(x)

def tests():
    setup()
    torch.set_num_threads(2)
    torch.manual_seed(2263)
    from test_x4_sub200 import initialize_fixture
    w=initialize_fixture(build(settings(depth=1,width=48)))
    layer=retarget(w,[16],[0],0,['row2']).core.feats[0].meda
    for i,part in enumerate(PARTS):
        p=16
        layer.partition=part
        layer.overlap=i%2
        x=torch.randn(1+i%2,30,35,44,requires_grad=True)
        z=local(layer,x,p)
        exact=dense(layer,x,p)
        torch.testing.assert_close(z,exact,rtol=5e-5,atol=3e-6)
        proj=torch.randn_like(z)
        g=torch.autograd.grad(z,x,proj)[0]
        ref=torch.autograd.grad(exact,x,proj)[0]
        torch.testing.assert_close(g,ref,rtol=1e-4,atol=5e-6)
        print(part,'output',float((z-exact).detach().abs().max()),'gradient',float((g-ref).abs().max()),flush=True)
    device=torch.device('cpu')
    for p in [12,16,20,24]:
        for o in [0,1]:
            for h,w in [(72,93),(180,320),(270,480)]:
                src,take,scale=geometry(h,w,p,device,o)
                a,b,s=column_layout(h,w,p,device,o)
                assert torch.equal(src.view(-1,p,p).transpose(1,2).reshape(-1),a)
                assert torch.equal(take<0,b<0)
                assert torch.equal(src[take[take>=0].long()],a[b[b>=0].long()])
                assert torch.equal(s,scale)
    print('partition forward, backward and layouts passed')
if __name__=='__main__':tests()
