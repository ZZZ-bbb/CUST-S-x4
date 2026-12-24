"""CPU-only ridge calibration and selection on disjoint DIV2K training images."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import itertools
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import x4_four_ridge as ridge
from x4_depth_model import DEPTH_ROOT,from_eight,export,load_depth,param_count,windows_for,SOURCE_WINDOWS
from x4_four_eval import teacher,setup,tr,read,SHA

# Each digit denotes a teacher feature to match. Within a merged stage we
# test every original block from that span, preserving its own window size.
priority=['1234578','123478','1234568','123458','1234678','123468','1235678','123578',
          '1245678','124578','1345678','134578','2345678','234678']


def order():
    paths=[]
    for depth in (7,6):
        for pick in itertools.combinations(range(1,8),depth-1):
            paths.append(''.join(map(str,pick))+'8')
    result=list(dict.fromkeys(priority+paths))
    assert len(result)==28 and set(paths)==set(result)
    return [tuple(map(int,p)) for p in result]


def evaluate(net,x,y):
    high=ridge.apply(net,x).clamp_(0,1).mul_(255).round_().div_(255)
    err=((high-y)*high.new_tensor([65.481,128.553,24.966])[None,:,None,None]).sum(1)/255
    scores=-10*err[:,8:-8,8:-8].square().mean((1,2)).log10()
    assert scores.isfinite().all()
    return scores.double().numpy()


@torch.inference_mode()
def main():
    started=time.monotonic()
    setup()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    nfit,ncheck=96,32
    root=DEPTH_ROOT
    root.mkdir(exist_ok=True,parents=True)
    # Reuse the same disjoint train-only calibration split, redirecting all
    # outputs from the imported helpers into this dedicated experiment folder.
    ridge.CAL=root
    ridge.GROUPS=order()
    parent=teacher('cpu')
    original=parent.core
    assert tuple(b.patch_size for b in original.feats)==SOURCE_WINDOWS
    tiles,y=ridge.input_tiles(nfit,ncheck)
    cal=read(root/'calibration.json')
    ids=[r[1] for r in cal['positions']]
    assert len(set(ids))==len(ids)==nfit+ncheck
    assert all(r[0]=='DIV2K' and 1<=int(r[1])<=800 for r in cal['positions'])
    assert all(z.device.type=='cpu' for z in parent.parameters())
    x=tiles[nfit:]
    targets=[ridge.apply(original.to_feat,tiles)]
    for j,b in enumerate(original.feats):
        targets.append(ridge.apply(b,targets[-1]))
        print('Teacher',j+1,round(time.monotonic()-started,1),flush=True)
    base=evaluate(parent,x,y)
    print('DIV2K train-only reference',float(base.mean()),flush=True)

    @lru_cache(maxsize=18)
    def prefix(path):
        if not path:return targets[0],()
        lo=path[-2] if len(path)>1 else 0
        hi=path[-1]
        if hi==len(path):
            params=tuple((i,None,None,dict(target=i,kept=i,reg=None,reason='unmodified prefix'))
                         for i in range(1,hi+1))
            return targets[hi],params
        s,items=prefix(path[:-1])
        goal=targets[hi]-s
        best=None
        for idx in range(lo+1,hi+1):
            block=original.feats[idx-1]
            acts=ridge.apply(lambda z:block.meda(block.cust(z),block.patch_size),s)
            (err,w,bias,reg),orig=ridge.solve(acts,goal,block.mid_conv,nfit)
            if best is None or err<best[0]:
                after=ridge.apply(lambda z:F.conv2d(z,w,bias,padding=1),acts)
                best=(err,after+s,idx,w,bias,
                      dict(target=hi,kept=idx,reg=reg,before=orig,after=err))
        err,new,idx,w,bias,details=best
        assert new.isfinite().all()
        return new,items+((idx,w,bias,details),)

    trial=[]
    selection={}
    if (root/'screen.json').exists():
        previous=read(root/'screen.json')
        assert previous['teacher']==SHA and abs(previous['reference']-base.mean())<1.e-7
        assert previous['calibration_sha']==tr.digest(root/'calibration.json')
        assert previous['code_sha']==tr.digest(Path(__file__))
        trial=previous['trials']
        selection=previous['selection']
        for entry in trial:assert tr.digest(root/entry['file'])==entry['sha']
    for path in ridge.GROUPS:
        key=''.join(map(str,path))
        name=f'd{len(path)}_align_{key}'
        if any(q['name']==name for q in trial):continue
        s,rows=prefix(path)
        keep=[q[0] for q in rows]
        m=from_eight(parent,keep)
        for block,(_,w,bias,_) in zip(m.core.feats,rows):
            if w is None:continue
            block.mid_conv.weight.copy_(w)
            block.mid_conv.bias.copy_(bias)
        filename=name+'.pt'
        export(m,root/filename,keep,aligned=list(path),source_sha=SHA)
        net=load_depth(root/filename)
        replay=ridge.apply(lambda a:net.core.feats(net.core.to_feat(a)),x)
        assert torch.equal(replay,s[nfit:]),float((replay-s[nfit:]).abs().max())
        vals=evaluate(net,x,y)
        tr.write_rows(root/(name+'_tiles.csv'),[
            dict(id=ids[nfit+i],psnr=float(score),reference=float(base[i]),delta=float(score-base[i]))
            for i,score in enumerate(vals)])
        result=dict(name=name,file=filename,depth=len(path),params=param_count(len(path)),
                    keep=keep,windows=list(windows_for(keep)),aligned=list(path),
                    fit=[r[-1] for r in rows],psnr=float(vals.mean()),delta=float((vals-base).mean()),
                    sha=tr.digest(root/filename),replay_max=0.)
        trial.append(result)
        depth=str(len(path))
        if depth not in selection or selection[depth]['psnr']<result['psnr']:
            selection[depth]=result
        screening=dict(teacher=SHA,reference=float(base.mean()),selection=selection,trials=trial,
                       calibration_sha=tr.digest(root/'calibration.json'),code_sha=tr.digest(Path(__file__)),
                       elapsed=round(time.monotonic()-started,2),complete=len(trial)==len(ridge.GROUPS),
                       protocol='DIV2K train 96 disjoint fit images, 32 disjoint development images. One 64px LR tile per image. Source windows retained. Mean Y-PSNR, uint8 RGB, crop 8 HR pixels. No validation or test data.',
                       nfit=nfit,ncheck=ncheck)
        tr.atomic_json(root/'screen.json',screening)
        print(f"{len(trial):2d}/{len(ridge.GROUPS)}",name,'kept',''.join(map(str,keep)),
              'delta',round(result['delta'],6),'best',
              {k:v['name'] for k,v in selection.items()},'seconds',screening['elapsed'],flush=True)
    print('Completed',round(time.monotonic()-started,1),flush=True)


if __name__=='__main__':main()
