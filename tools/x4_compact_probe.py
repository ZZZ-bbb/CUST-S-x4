"""Single pass attention and data-consistency probes, DIV2K validation only."""
import argparse
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from x4_compact import OUT, PATCHES, setup, count, load
from x4_compact_fast import deploy, load_deploy, save_deploy
from x4_compact_ablate import get_pairs
from train_x4 import get_rows, metrics, atomic_json, write_rows, digest
from train_x4_compact import PUB,stamp

def centered_group(self,x):
    gx,ph,pw=self.window_group_partition(x)
    basis=gx.detach().mean(3)
    result=torch.einsum('b g w p c, b g k c -> b g w p k',gx,basis)
    mag=basis.square().sum(-1)[:,:,None,None,:].clamp_min(1e-9)
    if self.factor>0:
        result=result*mag.pow(-self.factor/2)
    else:
        result=result+.5*self.factor*mag
    return self.window_group_reverse(self.cana(gx,result),x.shape,(ph,pw))


def apply(model,offset,meda=1.,cust=1.,factor=0.):
    # Scaling K changes only the logits. Q in MEDA feeds a separate spatial convolution.
    # Fold scalar logit factors into the deployed weights with fold() below.
    for size,block in zip(PATCHES,model.feats):
        block.patch_size=size+offset
        att=block.cust.attn
        block.meda.attn.scale=30**(-.5)*meda
        att.scale=30**(-.5)*cust
        att.factor=factor
        if factor!=0:
            att.forward=types.MethodType(centered_group,att)
        elif 'forward' in vars(att):
            del att.forward


@torch.no_grad()
def fold(model,offset,meda=1.,cust=1.):
    apply(model,offset)
    for b in model.feats:
        b.meda.attn.qkv.weight[30:60].mul_(meda)
        b.cust.attn.qvg.weight[:30].mul_(cust)
        b.cust.attn.qvg.bias[:30].mul_(cust)
    return model


def read_model(weight):
    path=OUT/weight
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if obj['format'].endswith('v1'):return deploy(load(path))
    return load_deploy(path)


def projection(pred,x,limit=1.,threshold=0.,strength=1.):
    down=F.interpolate(pred.clamp(0,1),scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
    err=(x-down).clamp(-limit/255,limit/255)
    if threshold:err=err.sign()*(err.abs()-threshold/255).clamp_min(0.)
    return pred+strength*F.interpolate(err,scale_factor=4,mode='bicubic',align_corners=False)


@torch.inference_mode()
def sweep(a):
    setup()
    start=time.monotonic()
    m=read_model(a.weight).cuda().eval()
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    vali=get_rows(False)[1]
    ids=[i for i in range(100) if a.group=='all' or ((i%4==0)==(a.group=='screen'))]
    rows=[vali[i] for i in ids]
    baseline=(a.offset,1.,1.,0.)
    modes={'base':baseline}
    if a.test=='temperature':
        for scale in [.90,.95,1.05,1.1,1.2]:
            modes['m'+str(scale)]=(a.offset,scale,1.,0.)
        for scale in [.9,1.1]:
            modes['c'+str(scale)]=(a.offset,1.,scale,0.)
    elif a.test=='centroid':
        for factor in [.05,.20,.5,1.,-.15,-.5,-1.]:
            modes['cluster'+str(factor)]=(a.offset,1.,1.,factor)
    elif a.test=='windows':
        for off in [0,2,4,6,8]:
            if off!=a.offset:modes['w'+str(off)]=(off,1.,1.,0.)
    else:
        for spec in a.set:
            off,tm,tc=spec.split(',')
            modes[spec]=(int(off),float(tm),float(tc),0.)
    cfg=dict(vars(a),sha=digest(OUT/a.weight),ids=[r['id'] for r in rows],modes=modes)
    atomic_json(folder/'config.json',cfg)
    entries=[]
    def public():
        if a.live:
            status=dict(updated=stamp(),elapsed=time.monotonic()-start,step=len(entries),steps=len(rows),loss=[],valid=[],
                        stage='complete' if len(entries)==len(rows) else 'validating',config=dict(kind='probe',name=a.name,params=count(m)),
                        description='DIV2K 单次前向对照，检查窗口、注意力尺度与降采样一致性。')
            atomic_json(folder/'status.json',status)
            atomic_json(PUB,status)
    public()
    for item,(x,y) in zip(rows,get_pairs(rows)):
        record={'id':item['id']}
        def evaluate(key,pred):
            score=metrics(y,pred.clamp(0,1).mul(255).round())
            record[key+'_p'],record[key+'_s']=score.tolist()
        for key,args in modes.items():
            apply(m,*args)
            sr=m(x)
            evaluate(key,sr)
            if a.each:
                evaluate(key+'_bounded',projection(sr,x,limit=.5))
            if a.project and key=='base':
                for lim,dead,alpha in [(8,0,1),(1,0,1),(.5,0,1),(1,.25,1),(1,0,.5)]:
                    evaluate(f'bp{lim}_{dead}_{alpha}',projection(sr,x,lim,dead,alpha))
        entries.append(record)
        if len(entries)%10==0 or len(entries)==len(rows):
            write_rows(folder/'scores.csv',entries)
            avg={key:float(np.mean([r[key] for r in entries])) for key in record if key!='id'}
            atomic_json(folder/'means.json',avg)
            public()
            print(len(entries),round(time.monotonic()-start,2),{k:round(v-avg['base_p'],6) for k,v in avg.items() if k.endswith('_p')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--weight',default='converted.pt')
    parser.add_argument('--group',choices=['all','screen','hold'],default='screen')
    parser.add_argument('--offset',type=int,default=4)
    parser.add_argument('--test',choices=['temperature','centroid','windows','compare'],default='temperature')
    parser.add_argument('--set',nargs='+',default=[])
    parser.add_argument('--project',action='store_true')
    parser.add_argument('--each',action='store_true')
    parser.add_argument('--live',action='store_true')
    sweep(parser.parse_args())
