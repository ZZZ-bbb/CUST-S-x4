"""Evaluate 500-step A/G/H on identical regions fixed by the released EMA.
Use the same block grid and ties as the E/F frozen-model diagnostic.
"""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

import cust_windows
import x4_cust_region_probe as probe
from x4_cust_dino import network, tensor, MODEL, SHA
from train_x4 import RUN, read_csv, write_rows, atomic_json, require, get_rows, get_pair, digest

OUT=RUN/'jepa_gh'
AN=OUT/'analysis'
SEED=2304
STEP=500
GROUPS=('EMA','A','G','H')


def models():
    nets={k:network() for k in GROUPS}
    for k in GROUPS[1:]:
        root=RUN/'jepa' if k=='A' else OUT
        state=torch.load(root/f'{k}_{STEP:06d}.pt',map_location='cpu',weights_only=True)
        require(state['step']==STEP and state['mode']==k,k)
        nets[k].load_state_dict(state['params'],strict=True)
    return nets


def paired(rows):
    idx=np.random.default_rng(SEED).integers(0,len(rows),(20000,len(rows)))
    result={}
    for subset in ('top','rest'):
        values={k:np.array([r[k+'_'+subset] for r in rows]) for k in GROUPS}
        result[subset]={'psnr':{k:float(x.mean()) for k,x in values.items()}}
        for p,q in [('G','A'),('H','G'),('G','EMA'),('H','EMA'),('H','A')]:
            d=values[p]-values[q]
            lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
            result[subset][p+'-'+q]=dict(mean=float(d.mean()),low=float(lo),high=float(hi),
                                         wins=int((d>0).sum()),losses=int((d<0).sum()))
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cust_windows.install()
    AN.mkdir(parents=True,exist_ok=True)
    _,valid=get_rows(False)
    prev=read_csv(RUN/'jepa_ef'/'analysis'/'cust_regions.csv')
    original=read_csv(RUN/'jepa'/'valid_000000.csv')
    a=read_csv(RUN/'jepa'/f'valid_{STEP:06d}.csv')
    gh=read_csv(OUT/f'valid_{STEP:06d}.csv')
    ids=[r['id'] for r in valid]
    require(len(ids)==len(set(ids))==100 and all([r['id'] for r in f]==ids for f in (prev,original,a,gh)),'image order')
    nets=models()
    hooks=[b.meda.lth.register_forward_hook(probe.energy_hook) for b in nets['EMA'].feats]
    rows=[]
    worst=0.
    for i,r in enumerate(valid):
        probe.scores.clear()
        low,high=get_pair(r,False)
        x=tensor(low)/255.
        y=tensor(high)
        rgb2y=y.new_tensor([65.481,128.553,24.966]).view(1,3,1,1)/255.
        row=dict(id=r['id'])
        ref={'EMA':original[i]['A_psnr'],'A':a[i]['A_psnr'],'G':gh[i]['G_psnr'],'H':gh[i]['H_psnr']}
        for k,net in nets.items():
            sr=net(x).clamp(0,1).mul(255.).round()
            if k=='EMA':
                require(len(probe.scores)==8,'hook count')
                raw=torch.stack(probe.scores)
                change=(raw/raw.mean((-1,-2),keepdim=True).clamp_min(1e-10)).mean(0)[1].flatten().cpu().double().numpy()
                n=change.size
                count=round(.20*n)
                require(n==int(prev[i]['eligible']) and count==int(prev[i]['top_count']),'block mismatch')
                tie=np.random.default_rng(SEED+i+1).random(n)
                order=np.lexsort((tie,-change))
                top,rest=order[:count],order[count:]
                row.update(eligible=n,selected=count)
            err=((sr-y)*rgb2y).sum(1,keepdim=True).square()
            check=float(10*torch.log10(255**2/err[:,:,4:-4,4:-4].mean()))
            worst=max(worst,abs(check-float(ref[k])))
            require(worst<1e-4,f'{k} full-image replay {i} {worst}')
            mse=probe.blocks(F.avg_pool2d(err,4,4)[0,0]).flatten().cpu().double().numpy()
            require(len(mse)==n and np.isfinite(mse).all(),'MSE')
            if k=='EMA':
                share=float(mse[top].sum()/mse.sum())
                require(abs(share-float(prev[i]['meda_change']))<1e-6,'frozen region drift')
                row['ema_error_share']=share
            for name,indices in [('top',top),('rest',rest)]:
                v=mse[indices].mean()
                require(v>0,'zero MSE')
                row[k+'_'+name]=float(10*np.log10(255**2/v))
        rows.append(row)
        if (i+1)%10==0:print('Fixed regions',i+1,flush=True)
    for h in hooks:h.remove()
    require(digest(MODEL)==SHA,'original changed')
    result=dict(n=len(rows),step=STEP,source='released EMA MEDA changes, fixed for all arms',seed=SEED,
                fraction=.2,n_bootstrap=20000,blocks=sum(r['eligible'] for r in rows),
                selected=sum(r['selected'] for r in rows),max_full_psnr_error=worst,
                error_share=float(np.mean([r['ema_error_share'] for r in rows])),**paired(rows))
    write_rows(AN/'regions.csv',rows)
    atomic_json(AN/'regions.json',result)
    print(result)


if __name__=='__main__':main()
