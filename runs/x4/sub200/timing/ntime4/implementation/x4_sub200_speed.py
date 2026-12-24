"""Measure actual latency of a structured x4 network relative to the locked x4 reference."""
from pathlib import Path
import time,sys,os,argparse
from collections import defaultdict
import torch
from torch import nn
import numpy as np
from x4_sub200 import check,ROOT,setup
from x4_sub200_hybrid import load,Fast
from x4_sub200_fast import kernels,plain,shape
from x4_four_eval import teacher,SHA,TEACHER,tr,stamp,read
from x4_compact_speed import bench,latency

def sources(path=None):
    names=['x4_sub200.py','x4_sub200_fast.py','x4_sub200_cuda.py','x4_sub200.cu','x4_sub200_joint.py','x4_sub200_joint.cu','x4_sub200_ffn.cu']
    if path is not None:
        spec=torch.load(path,map_location='cpu',weights_only=True)['spec']
        if 'branches' in spec:names.append('x4_sub200_hybrid.py')
        if 'partition' in spec:names.append('x4_sub200_partition.py')
        if 'routes' in spec:names.extend(('x4_sub200_routes.py','x4_sub200_routes_fast.py'))
    return {k:tr.digest(Path(__file__).parent/k) for k in names}

def choose(path,tag):
    if tag=='parent':return teacher('cuda')
    if tag=='parent_fast':
        from x4_sub200_tune import reference_fast
        return reference_fast()
    net=load(path,'cuda')
    if tag=='torch':return net
    if tag in ('fast','ordered'):return Fast(net,tag=='ordered')
    raise ValueError(tag)

def real_inputs(rounds):
    valid=tr.get_rows(False)[1]
    eligible=[r for r in valid if int(r['lr_height'])>=270 and int(r['lr_width'])>=480]
    assert 0<rounds<=len(eligible)
    take=np.random.default_rng(124656).permutation(len(eligible))[:rounds]
    return [eligible[j] for j in take]

@torch.no_grad()
def time_frames(models,h,w,rows):
    # Match the CLI's RGB layout. Use a different real frame every round.
    from concurrent.futures import ThreadPoolExecutor
    def crop(r):
        x=tr.get_pair(r,False)[0]
        a=(x.shape[0]-h)//2
        b=(x.shape[1]-w)//2
        return x[a:a+h,b:b+w].copy()
    with ThreadPoolExecutor(3) as pool:
        batch=[torch.from_numpy(v).to('cuda').permute(2,0,1)[None].float().div_(255.) for v in pool.map(crop,rows)]
    for model in models.values():model(batch[0])
    torch.cuda.synchronize()
    rng=np.random.default_rng(2304)
    times={k:[] for k in models}
    for image in batch:
        for name in rng.permutation(list(models.keys())):
            r=bench(lambda:models[name](image),inner=3 if h<256 else 2,rounds=1)
            times[name].append(r)
    stats={}
    for key,items in times.items():
        ms=[v['ms'] for v in items]
        stats[key]=dict(ms=float(np.median(ms)),observations=ms,extra_mib=max(v['extra_mib'] for v in items))
    return stats

@torch.no_grad()
def profile_fast(fast,h=180,w=320):
    core=fast.net.core
    x=torch.rand(1,3,h,w,device='cuda')
    cu=kernels(x.device)
    groups=defaultdict(list)
    storage=[]
    def run(key,fn):
        entry=bench(fn,inner=7,rounds=5)
        groups[key].append(entry['ms'])
        return fn()
    first=run('stem',lambda:plain(core.to_feat(x)))
    feat=first
    for i,b in enumerate(core.feats[:4]):
        run('whole_block',lambda:fast.block(cu,feat,b,h,w))
        skip,f=run('cluster',lambda:fast.cluster(cu,feat,b.cust,h,w))
        y=run('ffn1',lambda:fast.ffn(cu,skip,f,b.cust.ffn,h,w))
        res,norm=run('lth',lambda:fast.refine(cu,y,b.meda,h,w))
        skip,f=run('windows',lambda:fast.windows(cu,res,norm,b.meda,h,w,b.patch_size))
        y=run('ffn2',lambda:fast.ffn(cu,skip,f,b.meda.ffn,h,w))
        feat=run('mid',lambda:fast.middle(y,b.mid_conv,h,w)+feat)
    t=run('head',lambda:core.head(shape(first+feat,h,w).contiguous()))
    run('total',lambda:fast(x))
    for tag,ms in groups.items():print(tag, np.round(ms,4),flush=True)
    return dict(groups)

@torch.no_grad()
def run(a):
    setup()
    path=ROOT/a.model
    folder=ROOT/'timing'/a.name
    folder.mkdir(exist_ok=True,parents=True)
    assert not (folder/'results.json').exists()
    names=['parent']+(['parent_fast'] if a.matched else [])+list(a.modes)
    assert len(set(names))==len(names)
    models={t:choose(path,t) for t in names}
    sizes={t:check(m) for t,m in models.items()}
    assert sizes['parent']==296013 and len(set(sizes.values()))==2
    if a.matched:assert sizes['parent_fast']==296013
    student=sizes[a.modes[0]]
    assert student<200000
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
    cfg=dict(sha=tr.digest(path),file=a.model,model_code=sources(path),parent=SHA,device=torch.cuda.get_device_name(),
             torch=str(torch.__version__),gpu_capability=list(torch.cuda.get_device_capability()),dtype='fp32',tf32=False,
             batch=1,params=sizes,rounds=a.rounds,tag=a.name,started=stamp(),script=tr.digest(Path(__file__)),
             protocol='Same LR tensor supplied to each model, GPU-resident and already decoded. Single image x4, CUDA events. Random interleaved order. One full pass includes the consistency correction. No CUDA graph replay.')
    if a.matched:
        cfg['same_kernels_ref']=tr.digest(Path(__file__).with_name('x4_sub200_tune.py'))
    if a.real:
        crops=real_inputs(a.rounds)
        cfg['real_frames']=[r['id'] for r in crops]
        cfg['validation']=tr.digest(tr.MAN/'valid_x4.csv')
        cfg['protocol']+=' Center-cropped DIV2K validation LR, one photo per round. CLI input layout.'
    tr.atomic_json(folder/'protocol.json',cfg)
    if a.live:
        from train_x4_sub200 import publish
        publish(name=a.name,stage='timing',n=student,blocks=len(load(path).spec['layers']),step=0,steps=2,unit=' 组')
    shapes=[(180,320),(270,480)]
    rows=[];alltimes={}
    for idx,(h,w) in enumerate(shapes):
        inp=torch.rand(1,3,h,w,device='cuda')
        for t,network in models.items():
            z=network(inp)
            assert z.shape==(1,3,h*4,w*4) and z.dtype==torch.float32 and torch.isfinite(z).all()
        torch.cuda.synchronize()
        values=time_frames(models,h,w,crops) if a.real else latency(models,[(h,w)],a.rounds)[f'{h}x{w}']
        label=str(h*4)+'p'
        ref=values['parent']
        rng=np.random.default_rng(5377)
        indices=rng.integers(0,a.rounds,size=(20000,a.rounds))
        for key,item in values.items():
            ms=np.asarray(item['observations'])
            parent=np.asarray(ref['observations'])
            assert len(ms)==a.rounds and np.median(ms)==item['ms'] and np.all(ms>0)
            reps=np.median(parent[indices],axis=1)/np.median(ms[indices],axis=1)
            low,high=np.percentile(100*reps-100,[2.5,97.5])
            data=dict(output=label,model=key,params=sizes[key],ms=item['ms'],fps=1000/item['ms'],
                base=1000/ref['ms'],gain=100*(ref['ms']/item['ms']-1),lo=float(low),hi=float(high),
                peak_extra_mib=item['extra_mib'],p25=float(np.quantile(1000/ms,.25)),p75=float(np.quantile(1000/ms,.75)))
            if a.matched:
                other=values['parent_fast']
                ref_t=np.asarray(other['observations'])
                u=100*(np.median(ref_t[indices],axis=1)/np.median(ms[indices],axis=1)-1)
                limits=np.percentile(u,[2.5,97.5])
                data.update(matched_base=1000/other['ms'],matched_gain=100*(other['ms']/item['ms']-1),
                            matched_lo=float(limits[0]),matched_hi=float(limits[1]))
            rows.append(data)
            item.update(data)
            print(label,key,'FPS',round(data['fps'],4),'gain %',round(data['gain'],2),'interval',round(low,1),round(high,1),flush=True)
        alltimes[label]=values
        tr.write_rows(folder/'fps.csv',rows)
        if a.live:
            publish(name=a.name,stage='timing',n=student,blocks=len(load(path).spec['layers']),step=idx+1,steps=2,unit=' 组',
                    speed={s:q[a.modes[-1]] for s,q in alltimes.items()},
                    matched={s:q[a.modes[-1]] for s,q in alltimes.items()} if a.matched else None)
    if a.profile:
        tr.atomic_json(folder/'profile.json',profile_fast(models['fast']))
    assert sources(path)==cfg['model_code'] and tr.digest(path)==cfg['sha'] and tr.digest(TEACHER)==SHA
    tr.atomic_json(folder/'results.json',dict(**cfg,finished=stamp(),shapes=alltimes,csv_sha=tr.digest(folder/'fps.csv')))
    print('checked',a.name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--rounds',type=int,default=13)
    p.add_argument('--modes',nargs='+',default=['torch','fast'])
    p.add_argument('--profile',action='store_true')
    p.add_argument('--matched',action='store_true',help='Include an additional equally CUDA-optimized parent')
    p.add_argument('--real',action='store_true',help='Different DIV2K validation center crop per timing round')
    p.add_argument('--live',action='store_true')
    run(p.parse_args())
