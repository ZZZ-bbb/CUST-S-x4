"""Shape-based accounting of dense arithmetic, separate from measured GPU speed."""
import argparse
import math
import torch
from torch import nn
from x4_four_eval import teacher,tr
from x4_sub200 import ROOT,check,setup
from x4_sub200_hybrid import load
from cust_windows import axis

def count_ops(net,h,w):
    core=net.core
    n=h*w
    padded=math.ceil(h/64)*math.ceil(w/64)*4096
    def weight(mod):
        if isinstance(mod,(nn.Linear,nn.Conv2d)):return mod.weight.numel()
        return sum(weight(q) for q in mod.children())
    total={'stem':n*weight(core.to_feat),'cluster':0,'cluster_ffn':0,'lth':0,'windows':0,'window_ffn':0,'mid':0}
    routes=getattr(net,'spec',{}).get('routes',[])
    for j,b in enumerate(core.feats,1):
        m=b.meda
        if hasattr(b.cust,'ffn'):
            total['cluster']+=n*weight(b.cust.pe)
            total['cluster_ffn']+=n*weight(b.cust.ffn)
        if hasattr(b.cust,'attn'):
            a=b.cust.attn
            span=64+a.flank*2
            # All 64+2f entries are evaluated before / after the masked softmax.
            assign=64*30 if not routes or routes[j-1]==j else 0
            total['cluster']+=padded*(assign+weight(a.qvg)+span*(29+30)+weight(a.proj))
        if getattr(net,'spec',{}).get('transient') and hasattr(b.mid_conv,'center'):
            total['mid']+=8100*n+31*270*b.mid_conv.reduce.out_channels
        else:
            total['mid']+=n*weight(b.mid_conv)
        if hasattr(m,'ffn'):
            total['window_ffn']+=n*weight(m.ffn)
            total['lth']+=n*weight(m.lth)
        if not hasattr(m,'attn'):continue
        p=b.patch_size
        step=p-getattr(m,'overlap',2)
        size=len(axis(h,step,p)[0])*len(axis(w,step,p)[0])*p*p
        loc=m.attn
        # qkv has a custom module. Relative to the training implementation,
        # CUDA expansion of values follows the overlap reduction.
        width=loc.rank_q
        assert width==loc.rank_v==24
        total['windows']+=n*(loc.qkv.weight.numel()+weight(loc.gate)+weight(loc.proj)+weight(loc.expand))
        groups=1
        if hasattr(m,'partition'):
            from x4_sub200_partition import offset,stride,ordering
            groups=ordering(p,m.partition)[0]
            xy=offset(p,m.partition)
            if xy is not None:
                size=len(stride(h,p,m.overlap,xy[0])[0])*len(stride(w,p,m.overlap,xy[1])[0])*p*p
        total['windows']+=size*(weight(loc.extra)+weight(loc.pe)+(p*p//groups)*width*2)

    if hasattr(core,'head'):
        layers=core.head
        total['decoder']=n*(weight(layers[0])+weight(layers[1])+4*weight(layers[4])+16*weight(layers[7]))
    else:total['decoder']=n*(weight(core.upconv1)+4*weight(core.upconv2)+16*weight(core.last_conv))
    return dict(output=h*4,params=check(net),blocks=len(core.feats),mac=sum(total.values()),**total)

def account(paths):
    setup()
    ref=teacher('cpu')
    result=[]
    for h,w in [(180,320),(270,480)]:
        source=count_ops(ref,h,w)
        for key in ['parent',*paths]:
            t=source if key=='parent' else count_ops(load(ROOT/key),h,w)
            stats=dict(model=key,**t,reduction=100*(1-t['mac']/source['mac']))
            result.append(stats)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+')
    p.add_argument('--out')
    a=p.parse_args()
    records=account(a.models)
    for v in records:
        print(v['model'],v['output'],v['params'],round(v['mac']/1.e9,3),'GMAC',round(v['reduction'],2),'%')
    if a.out:
        assert a.out.isidentifier()
        tr.write_rows(ROOT/(a.out+'.csv'),records)
