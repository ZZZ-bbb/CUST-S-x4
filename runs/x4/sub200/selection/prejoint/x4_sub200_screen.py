"""Short synthetic FPS grid for preselecting computational budgets. No test scoring."""
import argparse
from pathlib import Path
import time
import torch
import numpy as np
from x4_sub200 import setup,count,ROOT
from x4_sub200_hybrid import load,Fast
from x4_sub200_variants import DIALS,variant
from x4_sub200_fast import kernels,geometry
from x4_four_eval import tr,stamp,teacher
from x4_sub200_tune import reference_fast
from x4_sub200_speed import sources
from x4_compact_speed import latency

@torch.no_grad()
def run(a):
    setup()
    core=teacher() if a.regular else reference_fast()
    base='parent' if a.regular else 'parent_fast'
    models={base:core}
    for key in a.models:
        net=load(ROOT/key)
        for dial in a.dials:
            candidate=variant(net,dial)
            name=key.split('/')[0]+'_'+dial
            assert name not in models
            models[name]=candidate.cuda() if a.regular else Fast(candidate.cuda())
    table=[]
    start=time.monotonic()
    def update(step):
        if not a.live:return
        from train_x4_sub200 import publish
        sizes=set(count(x) for k,x in models.items() if k!=base)
        impl='原生 PyTorch' if a.regular else '同等 CUDA 优化'
        publish(name=a.name,n=next(iter(sizes)) if len(sizes)==1 else None,stage='development',step=step,steps=2,
                unit=' 种分辨率',elapsed=round(time.monotonic()-start,1),title='推理结构筛选',
                description=f'用{impl}比较 {len(models)-1} 种结构和八块版。这里用合成张量初筛，定稿后用真实图片重新交错测速。')
    update(0)
    # Keep all geometries resident for this brief grid by testing one resolution at a time.
    for h,w in [(180,320),(270,480)]:
        geometry.cache_clear()
        values=latency(models,[(h,w)],a.rounds)[f'{h}x{w}']
        for key,v in values.items():
            r=dict(tag=key,output=h*4,ms=v['ms'],fps=1000/v['ms'],params=count(models[key]),gain=100*(values[base]['ms']/v['ms']-1))
            table.append(r)
            print(h*4,key,'fps',round(r['fps'],2),'% matched',round(r['gain'],1),flush=True)
        tr.write_rows(ROOT/(a.name+'.csv'),table)
        update(1 if h==180 else 2)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(sha={k:tr.digest(ROOT/k) for k in a.models},models={k:sources(ROOT/k) for k in a.models},when=stamp(),
        params={k:count(v) for k,v in models.items()},results=table,rounds=a.rounds,regular=a.regular))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    p.add_argument('--dials',nargs='+',default=['original','w16','w14','w12','w10'],choices=DIALS)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--regular',action='store_true')
    p.add_argument('--live',action='store_true')
    run(p.parse_args())
