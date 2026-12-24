"""Independent checks of paired validation and the masked prediction task."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from train_x4_four import Predictor,mask_input,features,tokens,checksum
from x4_four import load_four,PARAMS
from x4_four_eval import ROOT,read,teacher,tr,setup,reference,SHA,count


def paired_effect(rows, values, candidate, baseline):
    """Stratified paired bootstrap across photos, preserving dataset sizes."""
    assert len(rows)==len(values)
    diff=np.asarray(values,dtype='float64')
    assert diff.ndim==2 and diff.shape[1]==2 and np.isfinite(diff).all()
    gen=np.random.default_rng(4151)
    sets=np.array([r.get('dataset','DIV2K') for r in rows])
    samples=np.zeros((20000,2))
    for name in sorted(set(sets)):
        which=np.flatnonzero(sets==name)
        for i in range(0,len(samples),500):
            ids=gen.choice(which,(500,len(which)))
            samples[i:i+500]+=diff[ids].sum(1)
    limits=np.quantile(samples/len(rows),[.025,.975],axis=0)
    return dict(n=len(rows),candidate=candidate,baseline=baseline,delta=float(diff[:,0].mean()),
                ds=float(diff[:,1].mean()),lo=float(limits[0,0]),hi=float(limits[1,0]),
                ssim_lo=float(limits[0,1]),ssim_hi=float(limits[1,1]),median=float(np.median(diff[:,0])),
                wins=int((diff[:,0]>0).sum()),ties=int((diff[:,0]==0).sum()),losses=int((diff[:,0]<0).sum()))


def compare_csv(cand,base,label1,label2):
    a,b=tr.read_csv(cand),tr.read_csv(base)
    assert len(a)==len(b)==100
    assert [v['id'] for v in a]==[v['id'] for v in b]==[v['id'] for v in reference()]
    d=np.array([[float(x[k])-float(y[k]) for k in ('psnr','ssim')] for x,y in zip(a,b)])
    return paired_effect(a,d,label1,label2)


def review(folder):
    cfg=read(folder/'config.json')
    assert cfg['teacher_sha']==SHA and cfg['init_sha']==tr.digest(ROOT/'prune/cut_1278.pt')
    valid=read(folder/'valid.json')
    audit=read(folder/'audit.json')
    assert audit['teacher_frozen']
    assert all(g['aux']>0 and g['primary']>0 and abs(g['cos'])<=1.00001 for g in audit['gradients'])
    steps=[]
    for v in valid:
        path=folder/(v['tag']+'.pt')
        assert tr.digest(path)==v['sha']
        m=load_four(path)
        assert count(m)==sum(t.numel() for t in m.state_dict().values())==PARAMS
        assert not list(m.buffers()) and len(m.core.feats)==4
        assert all(p.isfinite().all() for p in m.parameters())
        step=v['step']
        if v['arm']!='jepa':continue
        a=next(t for t in valid if t['step']==step and t['arm']=='plain')
        effect=compare_csv(folder/(v['tag']+'.csv'),folder/(a['tag']+'.csv'),'jepa','plain')
        assert abs(effect['delta']-v['psnr']+a['psnr'])<1e-10
        steps.append(dict(step=step,plain=a['psnr'],jepa=v['psnr'],**effect))
    state=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    complete=state['step']==cfg['steps'] and len(steps)==len(cfg['checkpoint_steps'])
    if complete:
        assert audit['markers']==state['markers'] and state['gradients']==audit['gradients']
        for arm in cfg['arms']:
            fn=folder/f"{arm}_{cfg['steps']:06d}.pt"
            deployed=load_four(fn)
            prior=state['ema'][arm]
            assert set(prior)==set(deployed.state_dict())
            assert all(torch.equal(v,prior[k]) for k,v in deployed.state_dict().items())
    report=dict(steps=steps,complete=complete,n_train=800,n_valid=100,comparison='paired photos, 20000 bootstrap, 95%, single training seed',
                teacher=SHA,initialization=cfg['init_sha'],auxiliary_params=audit['head_parameters'],parameters=PARAMS,
                config_sha=tr.digest(folder/'config.json'),gradients=audit['gradients'])
    tr.atomic_json(folder/'paired_review.json',report)
    print('latest',steps[-1],flush=True)


@torch.no_grad()
def probe(folder,n):
    """Held-out center crops. Keep the mask fixed across photos for the context swap."""
    setup()
    tr.PATCH=64
    state=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    step=state['step']
    cfg=state['config']
    pred=Predictor().eval()
    pred.load_state_dict(state['head'])
    eight=teacher('cpu')
    model=load_four(ROOT/'prune/cut_1278.pt')
    model.load_state_dict(state['models']['jepa'])
    rows=tr.get_rows(False)[1][:n]
    assert 4<=n<=100 and n%4==0
    results=[]
    for start in range(0,n,4):
        low=[]
        for r in rows[start:start+4]:
            lr,_=tr.get_pair(r,False)
            y,x=((s-64)//2 for s in lr.shape[:2])
            low.append(torch.from_numpy(lr[y:y+64,x:x+64].copy()).permute(2,0,1))
        im=torch.stack(low).float().div(255)
        m=torch.zeros((4,16,16),dtype=torch.bool)
        for y,x in [(2,2),(10,2),(2,10),(10,10)]:
            m[:,y:y+4,x:x+4]=True
        assert int(m.sum())==4*64
        hidden=mask_input(im,m)
        # Perturbing the hidden LR pixels cannot alter context input.
        other=torch.where(m[:,None].repeat_interleave(4,2).repeat_interleave(4,3),1.-im,im)
        assert torch.equal(hidden,mask_input(other,m))
        ctx=features(model.core,hidden)
        target=F.layer_norm(tokens(features(eight.core,im)),(30,))
        estimate=pred(ctx,m)
        # No key or value in a masked token can affect the predictor readout.
        noisy=torch.where(m[:,None].repeat_interleave(4,2).repeat_interleave(4,3),torch.randn_like(ctx),ctx)
        error=(pred(noisy,m)-estimate).abs().max().item()
        assert error<1e-5
        avg=F.layer_norm(tokens(ctx),(30,))
        avg=(avg*(~m).flatten(1)[:,:,None]).sum(1,keepdim=True)/192
        def loss(x,t=target):
            return ((1.-F.cosine_similarity(x,t,dim=-1))*m.flatten(1)).sum(1)/64
        def center(x):
            return x-x.mean(1,keepdim=True)
        cur,swap,global_mean,spatial_shuffle,centered,centered_swap=[
            v.tolist() for v in (loss(estimate),loss(estimate.roll(1,0)),loss(avg),loss(estimate,target.flip(1)),
                                 loss(center(estimate),center(target)),loss(center(estimate.roll(1,0)),center(target)))]
        for i,r in enumerate(rows[start:start+4]):
            results.append(dict(id=r['id'],matched=cur[i],swapped=swap[i],spatial_shuffle=spatial_shuffle[i],
                                global_mean=global_mean[i],centered=1-centered[i],centered_swap=1-centered_swap[i],
                                hidden_kv_error=error))
    report=dict(step=step,n=n,by={k:float(np.mean([r[k] for r in results])) for k in results[0] if k!='id'},
                study='Fixed 4x16x16 hidden LR regions in center crops. Online student and fixed eight-block teacher. matched, swapped, spatial_shuffle, global_mean are cosine distances; centered and centered_swap are similarities after removing image means.',
                cfg=cfg['name'])
    tr.atomic_json(folder/f'probe_{step:06d}.json',report)
    tr.write_rows(folder/f'probe_{step:06d}.csv',results)
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',nargs='?',default='pair01')
    p.add_argument('--probe',type=int,default=0)
    a=p.parse_args()
    review(ROOT/a.folder)
    if a.probe:probe(ROOT/a.folder,a.probe)
