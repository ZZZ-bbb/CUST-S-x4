"""Validation-only pilot. Compare halo keys and staggered group boundaries.

The original 4096-position sort is preserved. A circular reindexing by s
after sorting changes where the 64-query partitions start, without changing
which pixels participate. The integer label mask is applied in all variants.
No variant is exported here, and no benchmark data enter this comparison.
"""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from x4_four_eval import tr,reference,stamp
from x4_sub200 import ROOT,check,setup
from x4_sub200_hybrid import load,Fast
from x4_sub200_routes_fast import RoutedFast
from x4_sub200_joint import regroup,apply
from x4_sub200_quality import groups
from x4_sub200_speed import sources
from x4_sub200_tune import reference_fast
from x4_compact_speed import latency

def options():
    yield 'same',{},[]
    for i in range(1,9):
        yield 'h'+str(i),{},[i]
    for places in ['1357','24','578','78','1234','5678','12345678']:
        yield 'h'+places,{},list(map(int,places))
    for places in ['2','23','24','234','6','8','68','2468','2368','23468']:
        yield 's'+places,{int(i):32 for i in places},[]
    for step in (16,24,40,48):
        yield 'st'+str(step),{2:step,3:2*step%64,4:3*step%64,6:step,8:step},[]
    for places in ['1','3','5','7','58','78','157','1357']:
        yield 'm'+places,{i:32 for i in (2,4,6,8)},list(map(int,places))

def roll(path,shift):
    if not shift:return path
    def rolled(t):return torch.roll(t.reshape(-1,4096),-shift,dims=1).reshape_as(t)
    return tuple(rolled(t) for t in path)

class Trial(RoutedFast):
    def __init__(self,net,shifts,include):
        super().__init__(net)
        assert all(j in self.repeated for j in self.routes)
        self.rules={}
        for i,b in enumerate(net.core.feats,1):
            b.cust.attn.flank=16 if i in include else 0
            self.rules[b.cust]=shifts.get(i,0)

    def routed(self,cu,x,b,h,w,path):
        shift=self.rules[b]
        if not shift and (not b.attn.flank or path is None):
            return super().routed(cu,x,b,h,w,path)
        n=h*w
        res=x.new_empty((n,30))
        norm=x.new_empty((n,30))
        pe=b.pe
        cu('pos_norm',32*n,x,pe.weight,pe.bias,b.norm1.norm.weight,b.norm1.norm.bias,res,norm,h,w)
        if path is None:path=regroup(cu,norm,h,w,self.exact)
        skip,f=apply(norm,res,b.attn,roll(path,shift))
        return self.ffn(cu,skip,f,b.ffn,h,w),path

@torch.no_grad()
def run(a):
    setup()
    torch.manual_seed(64923)
    folder=ROOT/'probe'/a.name
    folder.mkdir(exist_ok=False)
    path=ROOT/a.model
    init=load(path)
    config={k:dict(shifts=s,halo=m) for k,s,m in options()}
    assert a.name.isidentifier() and init.spec['routes']==[1,1,1,1,5,5,7,7]
    models={k:Trial(load(path,'cuda'),s,h) for k,s,h in options()}
    gold=Fast(init.cuda())
    assert all(check(net)==check(init)<200000 for net in models.values())
    inputs=tr.get_rows(False)[1]
    source=reference()
    ids,top=groups()
    assert len(inputs)==100 and ids==[r['id'] for r in source]==[r['id'] for r in inputs]
    meta=dict(config=config,model=a.model,sha=tr.digest(path),code=tr.digest(Path(__file__)),
        sources=sources(path),parameters=check(init),validation=tr.digest(tr.MAN/'valid_x4.csv'),
        top25=[ids[j] for j in top[:25]],rounds=a.rounds,device=torch.cuda.get_device_name())
    tr.atomic_json(folder/'selection.json',meta)
    def update(k,stage,steps,desc):
        if a.live:
            from train_x4_sub200 import publish
            publish(name=a.name,n=check(init),stage='development',step=k,steps=steps,
                title='分组边界对照',unit=' 张' if stage=='v' else ' 组',description=desc)
    for h,w in [(41,53),(128,128),(180,320)]:
        u=torch.rand(1,3,h,w,device='cuda')
        expected=gold(u)
        assert torch.equal(models['same'](u),expected)
        for m in models.values():
            z=m(u)
            assert z.shape==expected.shape and torch.isfinite(z).all()
    print(stamp(),'checked',len(models),'variants',flush=True)
    rows=[]
    now=time.monotonic()
    for j,q in enumerate(inputs):
        if j%5==0:update(j,'v',100,'比较同一份参数的分组边界和相邻键值范围。选型只用 DIV2K 验证图。')
        lr,hr=tr.get_pair(q,False)
        x,y=[torch.from_numpy(z.copy()).to('cuda').permute(2,0,1)[None].float() for z in (lr,hr)]
        x=x/255.
        scores=[]
        for k,m in models.items():
            z=m(x).clamp(0,1).mul(255.).round()
            err=(z-y)[:,:,4:-4,4:-4]
            lum=(65.481*err[:,0]+128.553*err[:,1]+24.966*err[:,2])/(255.*255.)
            scores.append(-10*torch.log10(lum.square().mean()))
        for k,psnr in zip(models,torch.stack(scores).cpu().tolist()):
            rows.append(dict(model=k,id=ids[j],psnr=psnr,loss=float(source[j]['psnr'])-psnr,top25=bool(j in top[:25])))
        if (j+1)%10==0:
            tr.write_rows(folder/'per_image.csv',rows)
            print(stamp(),'validation',j+1,'seconds',round(time.monotonic()-now,2),flush=True)
    table=[]
    for tag in models:
        vals=np.array([r['loss'] for r in rows if r['model']==tag])
        assert len(vals)==100 and np.isfinite(vals).all()
        mean=float(vals.mean())
        high=float(vals[top[:25]].mean())
        table.append(dict(model=tag,n=100,mean=mean,top25=high,score=.65*mean+.35*high,
                          under=int((vals<.15).sum()),p90=float(np.quantile(vals,.9))))
    table.sort(key=lambda r:r['score'])
    tr.write_rows(folder/'validation.csv',table)
    # Only time candidates with equal or superior validation objective and one
    # representative for each global change for context, using synthetic inputs.
    cost=next(q['score'] for q in table if q['model']=='same')
    keep={'same','h12345678','s2468','m1357'}
    keep.update(q['model'] for q in table if q['score']<=cost+.0003)
    selected={'parent':reference_fast(),**{k:v for k,v in models.items() if k in keep}}
    timings={}
    for i,(h,w) in enumerate([(180,320),(270,480)]):
        update(i,'t',2,'在两种分辨率的合成输入上比较候选。八块版也使用相同的 CUDA 优化。')
        key=f'{h}x{w}'
        out=latency(selected,[(h,w)],a.rounds)[key]
        timings[key]=out
        for row in table:
            ms=out.get(row['model'],{}).get('ms',0.)
            row['gain'+str(h*4)]=100.*(out['parent']['ms']/ms-1.) if ms else ''
    update(2,'t',2,'已完成分组边界与相邻候选对照。')
    assert tr.digest(path)==meta['sha'] and sources(path)==meta['sources']
    tr.atomic_json(folder/'timing.json',timings)
    tr.write_rows(folder/'summary.csv',table)
    print(stamp(),'complete',len(table),table[0],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--live',action='store_true')
    run(p.parse_args())
