"""Asymmetric global/local branches for the CUST x4 student.

A keeps the attention and FFN. F removes attention while retaining positional
encoding or LTH and the FFN. X is a true identity with no parameters.
"""
import torch
from torch import nn
import x4_sub200 as base
from x4_sub200_fast import Fast as CommonFast,shape,plain

class ClusterFFN(nn.Module):
    def __init__(self,branch):
        super().__init__()
        self.pe,self.norm2,self.ffn=branch.pe,branch.norm2,branch.ffn
    def forward(self,x):
        z=x+self.pe(x)
        h,w=z.shape[-2:]
        v=self.ffn(self.norm2(z).flatten(2).transpose(1,2),(h,w))
        return z+v.transpose(1,2).reshape_as(z)

class WindowFFN(nn.Module):
    def __init__(self,branch):
        super().__init__()
        self.lth,self.norm2,self.ffn=branch.lth,branch.norm2,branch.ffn
    def forward(self,x,p):
        t=self.lth(x).flatten(2).transpose(1,2)
        y=t+self.ffn(self.norm2(t),x.shape[-2:])
        return y.transpose(1,2).reshape_as(x)

class Pass(nn.Module):
    def forward(self,x,p=None):return x

class NoFFN(nn.Module):
    def forward(self,x,x_size):
        # The MEDA skip path already carries the full attention output.
        return 0.

def build(spec):
    net=base.build(spec)
    if 'branches' not in spec:return net
    assert len(spec['branches'])==len(net.core.feats)
    parts=spec.get('partition',['full']*len(net.core.feats))
    assert len(parts)==len(net.core.feats)
    for b,(g,l),part in zip(net.core.feats,spec['branches'],parts):
        assert g in ('A','F','X') and l in ('A','F','X')
        if g=='F':b.cust=ClusterFFN(b.cust)
        if g=='X':b.cust=Pass()
        if l=='F':b.meda=WindowFFN(b.meda)
        if l=='X':b.meda=Pass()
        if part!='full':
            import types
            from x4_sub200_partition import ordering,local
            assert l=='A' and b.meda.overlap in (0,1)
            ordering(b.patch_size,part)
            b.meda.partition=part
            b.meda.forward=types.MethodType(local,b.meda)
    omitted=spec.get('no_window_ffn',[])
    assert len(omitted)==len(set(omitted))
    for j in omitted:
        assert 1<=j<=len(net.core.feats) and spec['branches'][j-1][1]=='A'
        layer=net.core.feats[j-1].meda
        layer.ffn=NoFFN()
        layer.norm2=nn.Identity()
    if 'routes' in spec:
        from x4_sub200_routes import install
        install(net)
    base.check(net)
    return net.eval()

def load(path,device='cpu'):
    h=torch.load(path,map_location='cpu',weights_only=True)
    if 'branches' not in h['spec']:return base.load(path,device)
    assert h['format']==base.VERSION
    net=build(h['spec'])
    assert base.check(net)==h['count']==sum(t.numel() for t in h['params'].values())
    assert all(t.dtype==torch.float32 and t.isfinite().all() for t in h['params'].values())
    net.load_state_dict(h['params'],strict=True)
    return net.to(device).eval()

class BranchFast(CommonFast):
    def __init__(self,net,exact_assign=False):
        nn.Module.__init__(self)
        self.net=net
        self.exact=exact_assign
        assert base.check(net)==base.check(self)
        assert net.spec['group']==8 and net.spec['flank'] in (0,8,16)
        assert net.spec['windows']==[b.patch_size for b in net.core.feats]
        halos=net.spec.get('halos',[net.spec['flank']]*len(net.core.feats))
        assert len(halos)==len(net.core.feats)
        for b,(g,l),flank in zip(net.core.feats,net.spec['branches'],halos):
            if g=='A':
                a=b.cust.attn
                assert a.window_size==a.group_size==8 and a.qvg.weight.shape==(89,29)
                assert a.scale==30**(-.5) and a.flank==flank
            if l=='A':
                a=b.meda.attn
                assert a.extra.weight.shape==(24,6) and a.expand.weight.shape==(6,24)
                assert a.qkv.weight.shape==(78,29) and a.scale==30**(-.5)
            if l!='X':
                layer=b.meda.lth
                assert isinstance(layer,nn.Identity) or layer.gate_gen[0].weight.shape==(7,60,1,1)
            for branch in (b.cust,b.meda):
                for key in ('norm1','norm2'):
                    if hasattr(branch,key):
                        m=getattr(branch,key)
                        if isinstance(m,nn.Identity):
                            assert key=='norm2' and isinstance(branch.ffn,NoFFN)
                        else:assert m.norm.eps==1.e-6
        self.eval()

    def global_branch(self,cu,x,c,h,w):
        if isinstance(c,Pass):return x
        if isinstance(c,ClusterFFN):
            skip=torch.empty_like(x)
            norm=x.new_empty((h*w,29))
            z=plain(c.pe(shape(x,h,w)))
            cu('add_norm',32*h*w,x,z,skip,norm,h*w)
        else:
            skip,norm=self.cluster(cu,x,c,h,w)
        return self.ffn(cu,skip,norm,c.ffn,h,w)

    def local_branch(self,cu,y,m,h,w,p):
        if isinstance(m,Pass):return y
        z,norm=self.refine(cu,y,m,h,w)
        if hasattr(m,'partition'):
            from x4_sub200_partition import windows
            z,norm=windows(cu,z,norm,m,h,w,p)
        elif not isinstance(m,WindowFFN):
            z,norm=self.windows(cu,z,norm,m,h,w,p)
        if isinstance(m.ffn,NoFFN):return z
        return self.ffn(cu,z,norm,m.ffn,h,w)

    def middle(self,x,layer,h,w):
        if self.net.spec.get('transient') and isinstance(layer,base.CenterConv):
            # Reconstruct one 3x3 kernel per layer per frame. There is no
            # persistent expanded parameter, and this operation is timed.
            space=layer.reduce.weight.flatten(1)[:,:,None]*layer.space.weight.flatten(1)[:,None,:]
            weight=(layer.mix.weight.flatten(1)@space.flatten(1)).reshape(30,30,3,3)
            weight[:,:,1,1].add_(layer.center.weight.flatten(1))
            y=torch.nn.functional.conv2d(shape(x,h,w),weight,layer.center.bias,padding=1)
            return plain(y)
        return super().middle(x,layer,h,w)

    def block(self,cu,x,b,h,w):
        z=self.global_branch(cu,x,b.cust,h,w)
        z=self.local_branch(cu,z,b.meda,h,w,b.patch_size)
        return x+self.middle(z,b.mid_conv,h,w)

def Fast(net,exact_assign=False):
    if 'routes' in net.spec:
        from x4_sub200_routes_fast import RoutedFast
        return RoutedFast(net,exact_assign)
    if 'branches' in net.spec:return BranchFast(net,exact_assign)
    return CommonFast(net,exact_assign)
