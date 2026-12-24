"""Fit narrower FFNs using just the activation statistics on training pairs.

For each branch a 48 -> 32 channel fit is computed by backward elimination
under the observed Gram matrix. Rank the projected branches by the change
they induce on the original training patches after the RGB decoder. This
order is chosen before evaluating the held-out diagnostic patches.
"""
from x4_sub200_retarget import setup,stamp,ROOT,count,export,load,build,paired,resized,apply,tr,teacher
from x4_sub200_fit import shrink_ffn
from x4_sub200 import ffn_resize
from x4_four_eval import read
import argparse,copy,time
from pathlib import Path
import torch

def locate(net):
    return [m for b in net.core.feats for m in (b.cust,b.meda)]

def y(ps):
    return .299*ps[:,0]+.587*ps[:,1]+.114*ps[:,2]

def score(net,lr,hr):
    return -10*y((apply(net,lr).clamp(0,1)-hr)[...,12:-12,12:-12]).square().mean((1,2)).log10()

@torch.no_grad()
def run(a):
    setup()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    before=time.monotonic()
    src=load(ROOT/a.source).requires_grad_(False)
    assert len(src.core.feats)==8 and all(k.ffn.fc2.in_features==48 for k in locate(src))
    mods=locate(src)
    n=a.fit
    lr,hr,sample=paired(n,a.check,64,a.seed)
    assert 8<=a.rank<=n
    target=src.core.to_feat(lr[:n])
    fitted=[]
    info=[]
    for i,blk in enumerate(src.core.feats):
        features=[[],[]]
        def hook(k):
            def tap(layer,inputs):
                features[k].append(inputs[0].flatten(0,1)[::7].contiguous())
            return tap
        handles=[b.ffn.fc2.register_forward_pre_hook(hook(k)) for k,b in enumerate((blk.cust,blk.meda))]
        target=apply(blk,target)
        for h in handles:h.remove()
        for k,b in enumerate((blk.cust,blk.meda)):
            small=copy.deepcopy(b)
            ffn_resize(small,32)
            sample_x=torch.cat(features[k])
            distortion=shrink_ffn(b.ffn,small.ffn,sample_x)
            small.ffn.requires_grad_(False)
            fitted.append(small.ffn)
            info.append(dict(id=2*i+k,block=i+1,side=('global','local')[k],rms=distortion))
        print(stamp(),'fit',i+1,round(time.monotonic()-before,2),flush=True)
    rank_x=lr[:a.rank]
    expected=apply(src,rank_x).clamp(0,1)
    for j,m in enumerate(mods):
        keep=m.ffn
        try:
            m.ffn=fitted[j]
            change=y((apply(src,rank_x).clamp(0,1)-expected)[...,12:-12,12:-12])
            info[j]['impact']=float((change.square().mean((1,2)).sqrt()*255.).mean())
        finally:m.ffn=keep
        if j%4==3:print(stamp(),'ranked',j+1,round(time.monotonic()-before,2),flush=True)
    ids=sorted(range(len(info)),key=lambda i:info[i]['impact'])
    print(stamp(),'order',ids,flush=True)
    ref=score(teacher('cpu'),lr[n:],hr)
    source=score(src,lr[n:],hr)
    for name,k,dense,dropped in (
            ('a',16,[2,3,5,6,8],[]),
            ('b',16,[1,2,3,5,6,8],[4,7,8]),
            ('c',10,[3,5,8],[4,7,8]),
            ('d',13,[2,3,5,6,8],[4,5,6,7,8]),
            ('e',8,[3,5,8],[4,5,6,7,8]),
            ('f',16,[1,2,3,5,6,8],[4,5,6,7,8])):
        key=a.prefix+name
        assert key.isidentifier()
        if (ROOT/key/'train_check.json').exists():
            assert read(ROOT/key/'config.json')['args']==vars(a)
            continue
        net=resized(src,['AA']*8,dense,dropped,[16],[1,0],0)
        net.spec['transient']=True
        for j in ids[:k]:
            locate(net)[j].ffn=copy.deepcopy(fitted[j])
            net.spec['layers'][j//2][j%2]=32
        size=count(net)
        if size>=200000:
            print('excluded',key,size,flush=True)
            continue
        folder=ROOT/key
        folder.mkdir(exist_ok=False)
        cfg=dict(args=vars(a),source=tr.digest(ROOT/a.source),init=a.source,parameters=size,spec=net.spec,
                 narrow=ids[:k],gram_fit=info,sample=sample,script=tr.digest(Path(__file__)))
        tr.atomic_json(folder/'config.json',cfg)
        dest=folder/'initial.pt'
        export(net,dest,source=cfg['source'],calibration=tr.digest(folder/'config.json'))
        replay=load(dest)
        assert count(replay)==size and torch.equal(net(lr[:2]),replay(lr[:2]))
        actual=score(replay,lr[n:],hr)
        out=dict(loss=float((ref-actual).mean()),change=float((source-actual).mean()),reference=float(ref.mean()),
                 before=float(source.mean()),after=float(actual.mean()),n=a.check,params=size,sha=tr.digest(dest),
                 source=cfg['source'],dataset='DIV2K training patches only, diagnostics disjoint from calibration')
        tr.atomic_json(folder/'train_check.json',out)
        print(stamp(),key,size,round(out['loss'],5),round(time.monotonic()-before,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix')
    p.add_argument('source')
    p.add_argument('--fit',type=int,default=72)
    p.add_argument('--rank',type=int,default=24)
    p.add_argument('--check',type=int,default=48)
    p.add_argument('--seed',type=int,default=73534)
    p.add_argument('--threads',type=int,default=3)
    run(p.parse_args())
