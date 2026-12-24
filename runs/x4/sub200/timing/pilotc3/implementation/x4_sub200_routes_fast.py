"""CUDA runner with shared discrete groupings. No outputs are cached across frames."""
from functools import lru_cache
import torch
from torch.nn import functional as F
from x4_sub200_hybrid import BranchFast
from x4_sub200_fast import kernels,layout,shape,plain,project
from x4_sub200_routes import plan

@lru_cache(maxsize=12)
def group_offsets(length,device):
    # Constant group starts for a shape. Neither a parameter nor image data.
    return torch.arange(length//4096,dtype=torch.long,device=device)[:,None]*4096

def gather_channels(cu,norm,rows,offsets):
    # Reuse pack_sorted to load 29 of 30 channels directly in sorted order.
    # Its second output is scratch. The true inverse needs to distinguish
    # reflected copies and is kept separately in the per-image route.
    length=rows.numel()
    packed=norm.new_empty((length,29))
    scratch=torch.empty_like(rows)
    cu('pack_sorted',32*length,norm,offsets,rows,packed,scratch,length)
    return packed

class RoutedFast(BranchFast):
    def __init__(self,net,exact_assign=False):
        super().__init__(net,exact_assign)
        self.routes=plan(net.spec)
        self.repeated={j for j in self.routes if j>0 and self.routes.count(j)>1}

    def regroup(self,cu,norm,h,w):
        loc,inv=layout(h,w,norm.device)
        length=loc.numel()
        if self.exact:
            grouped=norm.index_select(0,loc).view(-1,4096,30)
            means=grouped.view(-1,64,64,30).mean(2)
        else:
            grouped=norm.new_empty((length//4096,4096,30))
            means=norm.new_empty((length//4096,64,30))
            cu('regroup',256*(length//64),norm,loc,grouped,means,length)
        scores=torch.bmm(grouped,means.transpose(1,2))
        if self.exact:
            labels=scores.argmax(-1)
            ids,index=labels.sort(1)
            ids=ids.int()
        else:
            labels=scores.new_empty(scores.shape[:2],dtype=torch.int32)
            cu('argmax64',32*length,scores,labels,length)
            ids,index=labels.sort(1)
        rows=loc.view(-1,4096).gather(1,index).flatten()
        where=inv.view(-1,4096).gather(1,index).flatten()
        return ids,rows,where

    def routed(self,cu,x,b,h,w,path):
        from x4_sub200_joint import block
        skip,f,path=block(cu,x,b,h,w,path,self.exact)
        return self.ffn(cu,skip,f,b.ffn,h,w),path

    def separate_routed(self,cu,x,b,h,w,path):
        n=h*w
        res=x.new_empty((n,30))
        norm=x.new_empty((n,30))
        pe=b.pe
        cu('pos_norm',32*n,x,pe.weight,pe.bias,b.norm1.norm.weight,b.norm1.norm.bias,res,norm,h,w)
        if path is None:
            ids,rows,where=self.regroup(cu,norm,h,w)
            offsets=rows.view(-1,4096)-group_offsets(rows.numel(),rows.device)
            path=ids,rows,where,offsets.flatten()
        ids,rows,where,offsets=path
        length=rows.numel()
        packed=gather_channels(cu,norm,rows,offsets)
        qvg=project(packed,b.attn.qvg)
        y=x.new_empty((length,30))
        cu('cana0',256*(length//64),packed,qvg,ids,y,length)
        z=project(y,b.attn.proj)
        skip=x.new_empty((n,30))
        f=x.new_empty((n,29))
        cu('cluster_res',32*length,res,z,where,skip,f,length)
        return self.ffn(cu,skip,f,b.ffn,h,w),path

    @torch.no_grad()
    def forward(self,x):
        assert x.ndim==4 and x.shape[:2]==(1,3) and x.dtype==torch.float32
        assert x.is_cuda and x.device.index==torch.cuda.current_device()
        assert not torch.is_autocast_enabled()
        h,w=x.shape[-2:]
        assert 32<h and 32<w and h*w<10_000_000
        cu=kernels(x.device)
        core=self.net.core
        first=plain(core.to_feat(x))
        y=first
        paths={}
        for j,(b,at) in enumerate(zip(core.feats,self.routes),1):
            if at not in self.repeated:
                y=self.block(cu,y,b,h,w)
                continue
            u,path=self.routed(cu,y,b.cust,h,w,None if at==j else paths[at])
            if at==j:paths[at]=path
            z=self.local_branch(cu,u,b.meda,h,w,b.patch_size)
            y=y+self.middle(z,b.mid_conv,h,w)
        sr=self.decode(core,shape(first+y,h,w).contiguous())+F.interpolate(x,scale_factor=4.,mode='bilinear',align_corners=False)
        back=F.interpolate(sr.clamp(0,1),scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
        return sr+F.interpolate((x-back).clamp(-.5/255.,.5/255.),scale_factor=4.,mode='bicubic',align_corners=False)
