"""CPU or GPU comparison on the 100 development images, holding test access out.

The CPU pass estimates a starting loss for allocating training. It does not
replace the CUDA deployment measurements on the frozen student.
"""
import os,sys
if '--gpu' not in sys.argv:
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
import argparse,time
import numpy as np
import torch
from x4_four_eval import tr,reference,stamp
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import load,Fast
from x4_sub200_variants import variant
from x4_sub200_quality import groups

def choose(path,device,fast):
    key,_,mode=path.partition('@')
    net=load(ROOT/key)
    if mode:
        assert 'branches' not in net.spec
        net=variant(net,mode)
    net.to(device)
    return Fast(net) if fast else net

@torch.inference_mode()
def run(a):
    setup()
    torch.set_num_threads(a.threads)
    device='cuda' if a.gpu else 'cpu'
    assert a.name.isidentifier() and (a.gpu or not a.fast)
    folder=ROOT/'probe'/a.name
    folder.mkdir(parents=True,exist_ok=a.resume)
    inputs=tr.get_rows(False)[1]
    source=reference()
    ids,top=groups()
    assert len(source)==len(inputs)==len(ids)==100
    assert ids==[r['id'] for r in source]==[r['id'] for r in inputs]
    # A permutation balanced across the four quartiles at each 4-frame boundary.
    rng=np.random.default_rng(374685)
    order=np.stack([rng.permutation(q) for q in top.reshape(4,25)]).T.reshape(-1)
    models={name:choose(name,device,a.fast) for name in a.models}
    assert len(models)==len(a.models)
    hashes={k:tr.digest(ROOT/k.partition('@')[0]) for k in a.models}
    counts={k:check(m) for k,m in models.items()}
    meta=dict(hashes=hashes,counts=counts,device=device,fast=a.fast,
        validation=tr.digest(tr.MAN/'valid_x4.csv'),top25=[ids[j] for j in top[:25]],order=[ids[j] for j in order])
    saved=[]
    if a.resume:
        from x4_four_eval import read
        assert read(folder/'selection.json')==meta
        for row in tr.read_csv(folder/'per_image.csv'):
            idx,j=divmod(len(saved),len(models))
            assert row['model']==a.models[j] and row['id']==ids[order[idx]]
            assert row['top25']==str(order[idx] in top[:25])
            row.update(psnr=float(row['psnr']),loss=float(row['loss']),top25=row['top25']=='True')
            saved.append(row)
    else:tr.atomic_json(folder/'selection.json',meta)
    offset,remainder=divmod(len(saved),len(models))
    assert not remainder and offset<=a.n
    print(stamp(),'starting at',offset,'of',a.n,flush=True)
    start=time.monotonic()
    def update(k):
        if not a.live:return
        assert a.gpu
        from train_x4_sub200 import publish
        sizes=set(counts.values())
        publish(name=a.name,n=next(iter(sizes)) if len(sizes)==1 else None,stage='development',step=k,steps=a.n,
                unit=' 张',elapsed=round(time.monotonic()-start,1),title='验证图像对照',
                description=f'在同一批 DIV2K 整图上比较 {len(models)} 个候选。检查平均 PSNR 和细节恢复情况。')
    update(offset)
    for k,i in enumerate(order[offset:a.n],offset+1):
        lr,hr=tr.get_pair(inputs[i],False)
        x,y=(torch.from_numpy(t.copy()).to(device).permute(2,0,1)[None].float() for t in (lr,hr))
        x=x/255.
        for tag,m in models.items():
            v=m(x).clamp(0,1).mul(255.).round()
            assert v.shape==y.shape
            err=(v-y)[:,:,4:-4,4:-4]
            z=(65.481*err[:,0]+128.553*err[:,1]+24.966*err[:,2])/(255.*255.)
            p=float(-10*torch.log10(z.square().mean()))
            d=float(source[i]['psnr'])-p
            saved.append(dict(model=tag,id=ids[i],psnr=p,loss=d,top25=bool(i in top[:25])))
        if k%4==0 or k==a.n:
            table=[]
            for tag in models:
                group=[o for o in saved if o['model']==tag]
                mean=np.mean([o['loss'] for o in group])
                high=np.mean([o['loss'] for o in group if o['top25']])
                score=.65*mean+.35*high
                table.append(dict(model=tag,n=k,params=counts[tag],mean=mean,top25=high,score=score))
            table.sort(key=lambda r:r['score'])
            tr.write_rows(folder/'per_image.csv',saved)
            tr.write_rows(folder/'summary.csv',table)
            update(k)
            print(stamp(),'images',k,'seconds',round(time.monotonic()-start,1),
                   [(r['model'].split('/')[0],round(r['mean'],5)) for r in table],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    p.add_argument('--n',type=int,default=100,choices=list(range(4,101,4)))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--fast',action='store_true')
    p.add_argument('--live',action='store_true')
    run(p.parse_args())
