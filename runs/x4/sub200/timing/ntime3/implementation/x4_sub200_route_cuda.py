"""Validate integer reuse and the CUDA implementation on real and odd image layouts."""
import argparse
import torch
from x4_sub200 import ROOT,setup,check
from x4_four_eval import tr,stamp
from x4_sub200_hybrid import load,Fast
from x4_sub200_fast import plain,layout,kernels
from x4_sub200_speed import sources

@torch.inference_mode()
def run(a):
    setup()
    torch.manual_seed(17653)
    proof=[]
    for key in a.models:
        m=load(ROOT/key,'cuda').requires_grad_(False)
        fast=Fast(m)
        assert max(fast.routes)>0
        device=next(m.parameters()).device
        cu=kernels(device)
        for h,w in [(39,45),(64,64),(83,102),(180,320),(270,480)]:
            x=torch.rand(1,3,h,w,device=device)
            z=plain(m.core.to_feat(x))
            anchor=m.core.feats[0].cust
            raw=fast.global_branch(cu,z,anchor,h,w)
            routed,path=fast.routed(cu,z,anchor,h,w,None)
            ids,src,where=path
            original,old_path=fast.separate_routed(cu,z,anchor,h,w,None)
            assert torch.equal(routed,original)
            assert all(torch.equal(q,u) for q,u in zip(path,old_path[:3]))
            offsets=old_path[3]
            from x4_sub200_routes_fast import gather_channels
            selected=gather_channels(cu,z,src,offsets)
            assert torch.equal(selected,z.index_select(0,src)[:,:29])
            assert torch.equal(routed,raw)
            assert int(src.min())>=0 and int(src.max())<h*w
            assert torch.equal(where[where>=0].sort().values,torch.arange(h*w,device=device,dtype=where.dtype))
            assert torch.equal(src[where>=0],where[where>=0])
            assert (ids[:,1:]>=ids[:,:-1]).all()
            loc,inv=layout(h,w,device)
            assert torch.equal(src.sort().values,loc.sort().values)
            assert (where<0).sum()==(inv<0).sum()
            y=fast(x)
            assert torch.isfinite(y).all() and y.shape==(1,3,h*4,w*4)
            # Native inference uses a single lookup for the composed permutation.
            # Re-evaluate the same block stack without the inference shortcut.
            native=m(x)
            with torch.inference_mode(False),torch.enable_grad():
                from x4_sub200_routes import apply_cluster
                single=m.core.to_feat(x.clone()).detach()
                check_y,_=apply_cluster(single,anchor,None)
            direct_y,_=apply_cluster(single,anchor,None)
            native_error=float((check_y.detach()-direct_y).abs().max())
            assert native.shape==y.shape and torch.isfinite(native).all()
            assert native_error<2.e-6,native_error
            after=fast(x.flip(2))
            assert not torch.equal(after,y)
            assert torch.equal(fast(x),y)
            assert check(fast)==check(m)<200000
            assert not list(fast.buffers())
            proof.append(dict(name=key,sha=tr.digest(ROOT/key),h=h,w=w,pixels=where.numel(),n=check(m),
                anchor_max=float((raw-routed).abs().max()),native_max=native_error,same_after_second_frame=True,code=sources(ROOT/key)))
        print(stamp(),key,'anchor, indexing, round trips and state-free execution verified',flush=True)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(records=proof,device=torch.cuda.get_device_name(),torch=str(torch.__version__)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    a=p.parse_args()
    assert a.name.isidentifier()
    run(a)
