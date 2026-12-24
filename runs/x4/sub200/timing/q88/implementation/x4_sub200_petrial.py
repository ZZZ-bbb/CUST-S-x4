"""Check the effect of computing the learned 3x3 position term across window edges."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
import argparse,time,types,copy
import torch
from torch.nn import functional as F
from x4_four_eval import tr,stamp
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import load
from x4_sub200_partition import permutation,offset,shifted,indices,take_row
from x4_sub200_variants import training_only

def blend(self,x,p):
    b,c,h,w=x.shape
    pattern=getattr(self,'partition','full')
    n,idx,inv=permutation(p,pattern,x.device)
    if offset(p,pattern) is not None:
        src,nh,nw,first,more,scale=shifted(h,w,p,self.overlap,pattern,x.device)[0]
    else:src,nh,nw,first,more,scale=indices(h,w,p-self.overlap,p,x.device)
    seq=self.lth(x).flatten(2).transpose(1,2)
    a=self.attn
    norm=self.norm1(seq)
    full=a.qkv(norm)
    qkv=take_row(full,src).reshape(b*nh*nw,p*p,-1)
    channel,q,k,v=a.split_features(qkv)
    def group(t):
        if idx is not None:t=t.index_select(1,idx)
        return t.contiguous().view(-1,1,p*p//n,24)
    y=F.scaled_dot_product_attention(group(q),group(k),group(v),scale=a.scale).reshape(-1,p*p,24)
    if inv is not None:y=y.index_select(1,inv)
    win=a.restore_values(y)
    alpha=self.edge_alpha
    if alpha!=1:
        pos=a.pe(channel.transpose(1,2).reshape(-1,c,p,p)).flatten(2).transpose(1,2)
        win=win+pos*(1.-alpha)
    if alpha:
        pos=a.pe(full[:,:,:30].transpose(1,2).reshape(b,c,h,w)).flatten(2).transpose(1,2)
        win=win+take_row(pos,src).reshape_as(win)*alpha
    win=win.reshape(b,-1,c)
    merged=take_row(win,first)
    for where,other in more:
        if b==1:merged[0].index_add_(0,where,win[0].index_select(0,other))
        else:merged.index_add_(1,where,win.index_select(1,other))
    z=seq+a.proj(merged*(a.act(a.gate(norm))*scale.reshape(1,h*w,1)))
    return (self.ffn(self.norm2(z),(h,w))+z).transpose(1,2).reshape(b,c,h,w)

@torch.no_grad()
def run(a):
    setup()
    torch.set_num_threads(a.threads)
    src=load(ROOT/a.source)
    model=copy.deepcopy(src)
    images,truth,chosen=training_only(a.n,64,'cpu')
    def output(net):return torch.cat([net(t).clamp(0.,1.) for t in images.split(4)])
    def score(out):
        z=(out-truth)[...,12:-12,12:-12]
        d=.299*z[:,0]+.587*z[:,1]+.114*z[:,2]
        return -10*d.square().mean((1,2)).log10()
    folder=ROOT/'probe'/a.name
    folder.mkdir(exist_ok=False)
    tr.atomic_json(folder/'selection.json',dict(inputs=chosen,source=a.source,sha=tr.digest(ROOT/a.source),
        protocol='Flickr2K train pairs, 12px border omitted. Full-range Y, floating RGB. Relative to the unmodified network.'))
    start=time.monotonic()
    original=output(src)
    base=score(original)
    active=[]
    for j,b in enumerate(model.core.feats,1):
        if not hasattr(b.meda,'attn'):continue
        active.append(j)
        b.meda.forward=types.MethodType(blend,b.meda)
        b.meda.edge_alpha=0.
    assert check(model)==check(src)
    assert torch.equal(model(images[:2]),src(images[:2]))
    trials=[('all',active,t) for t in (1.,.5,1.25,-.25)]
    trials.extend(('layer'+str(j),[j],1.) for j in active)
    rows=[]
    for name,switched,alpha in trials:
        for j in active:model.core.feats[j-1].meda.edge_alpha=alpha if j in switched else 0.
        y=output(model)
        d=score(y)-base
        item=dict(name=name,alpha=alpha,n=a.n,mean=float(d.mean()),p10=float(d.quantile(.1)),median=float(d.median()),
                 wins=int((d>0).sum()),rms=255.*float((y-original).square().mean().sqrt()))
        rows.append(item)
        tr.write_rows(folder/'summary.csv',rows)
        print(stamp(),name,alpha,round(item['mean'],6),round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('source')
    p.add_argument('--n',type=int,default=120)
    p.add_argument('--threads',type=int,default=4)
    cfg=p.parse_args()
    assert cfg.name.isidentifier()
    run(cfg)
