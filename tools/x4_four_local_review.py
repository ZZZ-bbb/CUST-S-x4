"""Probe spatial sensitivity and compare matched runs on held-out DIV2K photos."""
import argparse
from pathlib import Path
import torch

from x4_four_local import LocalPredictor,context_input,layer_norm,reconstruction
from train_x4_four import features
from x4_four_review import compare_csv
from x4_four_eval import ROOT,read,tr,setup,teacher
from x4_four import PARAMS,load_four,count


@torch.inference_mode()
def analyze(folder,n):
    setup()
    tr.PATCH=64
    ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    cfg=ck['config']
    assert cfg['method']=='local' and cfg['replay']=='pair01'
    step=ck['step']
    complete=step==cfg['steps']
    first=ROOT/cfg['replay']
    if complete:
        assert read(folder/'replayed.json')['sampler_state_match']
        ckpt=folder/f'ema_{step:06d}.pt'
        exported=load_four(ckpt)
        assert set(exported.state_dict())==set(ck['ema'])
        assert all(torch.equal(v,ck['ema'][k]) for k,v in exported.state_dict().items())
    steps=[]
    for item in ck['valid']:
        k=item['step']
        path=folder/(item['tag']+'.csv')
        effects={c:compare_csv(path,first/f'{c}_{k:06d}.csv','local',c) for c in ('plain','jepa')}
        steps.append(dict(step=k,psnr=item['psnr'],ssim=item['ssim'],**effects))
    model=load_four(ROOT/cfg['init'])
    model.load_state_dict(ck['model'])
    assert count(model)==PARAMS
    pred=LocalPredictor().eval()
    pred.load_state_dict(ck['head'])
    eight=teacher('cpu')
    rows=tr.get_rows(False)[1][:n]
    assert n%4==0 and 4<=n<=100
    results=[]
    m=torch.zeros((4,1,64,64),dtype=torch.bool)
    for i in (1,2):
        for j in (1,2):m[:,:,i::4,j::4]=True
    for start in range(0,n,4):
        images=[]
        for r in rows[start:start+4]:
            lr,_=tr.get_pair(r,False)
            y,x=((s-64)//2 for s in lr.shape[:2])
            images.append(torch.from_numpy(lr[y:y+64,x:x+64].copy()).permute(2,0,1))
        im=torch.stack(images).float().div(255)
        inp=context_input(im,m)
        assert torch.equal(inp,context_input(torch.where(m,1.-im,im),m))
        ctx=features(model.core,inp)
        goal=layer_norm(features(eight.core,im))
        out=pred(ctx,m)
        assert torch.equal(out,pred(torch.where(m,-ctx,ctx),m))
        def center(x):return x-x.mean((2,3),keepdim=True)
        vals=torch.stack([reconstruction(out,goal,m),reconstruction(out,goal.flip((2,3)),m),
                          reconstruction(out.roll(1,0),goal,m),
                          1.-reconstruction(center(out),center(goal),m),
                          1.-reconstruction(center(out.roll(1,0)),center(goal),m)],1).tolist()
        for i,v in enumerate(vals):
            results.append(dict(id=rows[start+i]['id'],**dict(zip(['matched','spatial_shuffle','swapped','centered','centered_swap'],v))))
    tr.write_rows(folder/f'probe_{step:06d}.csv',results)
    report=dict(step=step,n=n,complete=complete,steps=steps,head_parameters=count(pred),
                by={k:sum(r[k] for r in results)/n for k in results[0] if k!='id'},
                note='Fixed central 2x2 mask in each 4x4 LR cell. Matched, space-reversed and image-swapped cosine distances; centered metrics are cosine similarities. Online student on 64-pixel validation center crops.')
    tr.atomic_json(folder/f'probe_{step:06d}.json',report)
    print('local',step,report['by'],flush=True)
    if steps:print('comparison',steps[-1],flush=True)
    if complete:
        other=read(first/f'probe_{step:06d}.json')
        assert other['n']==n and other['step']==step
        items={}
        for name,obj in [('large',other),('local',report)]:
            v=obj['by']
            items[name]=dict(**v,position_delta=v['spatial_shuffle']-v['matched'],image_delta=v['swapped']-v['matched'])
        tr.atomic_json(ROOT/'mechanism.json',dict(step=step,n=n,methods=items,
                      note='Position reversal minus matched within each method. Grid sizes differ. Absolute cosine distances are not comparable between objectives.'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',nargs='?',default='local01')
    p.add_argument('--n',type=int,default=100)
    a=p.parse_args()
    analyze(ROOT/a.name,a.n)
