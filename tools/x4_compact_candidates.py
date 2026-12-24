"""Paired, full-image comparisons of calibrated attention candidates, using DIV2K only."""
import argparse
import time
import json
import math
import torch
from torch.nn import functional as F
import numpy as np
from x4_compact import OUT,count,PATCHES,setup
from x4_compact_fast import load_deploy,ranks_of
from x4_compact_share import sharing
from x4_compact_affine import affine
from x4_compact_probe import projection
from x4_compact_ablate import get_pairs
from x4_compact_windows import BUDGETS
from x4_compact_rankprobe import ops
from train_x4 import read_csv,get_rows,write_rows,atomic_json,digest,metrics
from train_x4_compact import PUB,stamp
from x4_compact_analysis import stats


def cost(net,method):
    sizes=[b.patch_size for b in net.feats]
    ranks=ranks_of(net)
    if ranks is None:
        # Formula in ops assumes the position projection is separate from QK.
        return None
    costs=ops(sizes,ranks)
    if not hasattr(net.feats[0].meda.attn,'extra'):return costs
    for h,w in BUDGETS:
        change=0
        for p,(r,_) in zip(sizes,ranks):
            n=math.ceil((h-2)/(p-2))*math.ceil((w-2)/(p-2))*p*p
            change+=4*r*r*n
            if method!='regular':change+=2*(30*30+30*2*r+30*60)*(n-h*w)
        for b in net.feats:
            att=b.cust.attn
            r=b.meda.attn.rank_q
            g=att.group_size
            flank=getattr(att,'flank',32)
            def cluster(group,margin,c):
                n=64*group**2*math.ceil(h/(8*group))*math.ceil(w/(8*group))
                return 2*n*(30*group**2+c*(c+60)+30*30+(64+2*margin)*(c+30))
            change+=cluster(10,32,30)-cluster(g,flank,att.qvg.in_features)
            if hasattr(b.meda.attn.qkv,'bias') and b.meda.attn.qkv.bias is not None:
                p=b.patch_size
                n=math.ceil((h-2)/(p-2))*math.ceil((w-2)/(p-2))*p*p
                change+=2*(2*r+60)*(n if method=='regular' else h*w)
            if method=='stream' and r%4:
                p=b.patch_size
                n=math.ceil((h-2)/(p-2))*math.ceil((w-2)/(p-2))*p*p
                change-=4*((-r)%4)*n*p*p
        costs[f'{h}x{w}']-=change*1e-9
    return costs


@torch.no_grad()
def model(path,offset,method):
    m=load_deploy(OUT/path)
    shifts={b.patch_size-p for b,p in zip(m.feats,PATCHES)}
    assert len(shifts)==1
    gain=(1+offset*.01)/(1+shifts.pop()*.01)
    for block,p in zip(m.feats,PATCHES):
        block.patch_size=p+offset
        a=block.meda.attn
        if gain!=1:
            if hasattr(a,'extra'):a.qkv.weight[30:30+a.rank_q].mul_(gain)
            elif hasattr(a,'rank_q'):a.qkv.weight[30+a.rank_q:30+2*a.rank_q].mul_(gain)
            else:a.qkv.weight[30:60].mul_(gain)
    return sharing(m,method).eval()


def candidates():
    return {
        'wide':('full01/ema_005000.pt',8),
        'thin':('thin01/ema_005000.pt',8),
        'r24':('basis24_init.pt',8),
        'r22':('basis22_init.pt',8),
        'r20':('basis20_init.pt',8),
        'r24p4':('basis24_init.pt',4),
        'r22p6':('basis22_init.pt',6),
        'r20p6':('basis20_init.pt',6),
        'spatial':('basis_spatial.pt',6),
        'mix':('basis_mixed.pt',6),
    }


def solutions(pred,x,kernels):
    down=F.interpolate(pred.clamp(0,1),scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
    error=x-down
    for tag,clamp in [('raw',None),('quarter',.25),('half',.5),('one',1.),('two',2.)]:
        mask=error if clamp is None else error.clamp(-clamp/255,clamp/255)
        kernel=kernels[tag]
        correction=F.conv2d(mask.reshape(-1,1,*mask.shape[-2:]),kernel,padding=1)
        yield tag,pred+F.pixel_shuffle(correction,4).reshape_as(pred)
        if clamp in [.5,1.]:
            v=F.interpolate(mask,scale_factor=4,mode='bicubic',align_corners=False)
            for strength in [.5,.75,1.,1.25]:
                yield f'{tag}_{strength}',pred+strength*v


@torch.inference_mode()
def evaluate(a):
    setup()
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    choices=candidates()
    if a.setting:
        choices={}
        for s in a.setting:
            tag,file,offset,*more=s.split(',')
            choices[tag]=(file,int(offset),*map(int,more))
    elif a.only:choices={k:choices[k] for k in a.only}
    methods=a.method
    models,info={},{}
    for label,(file,offset,*more) in choices.items():
        m=model(file,offset,methods)
        if a.reduction!='none':affine(m,a.reduction)
        group,flank=more or [10,32]
        for b in m.feats:
            b.cust.attn.group_size=group
            b.cust.attn.flank=flank
        info[label]=dict(file=file,sha=digest(OUT/file),offset=offset,count=count(m),ranks=ranks_of(m),cost=cost(m,methods),group=group,flank=flank)
        models[label]=m.cuda().eval()
    if a.kernels:
        obj=json.loads((OUT/a.kernels/'kernels.json').read_text(encoding='utf8'))
        assert obj['fitted']==800
        kernels={k:torch.tensor(v['weight'],device='cuda',dtype=torch.float32).view(16,1,3,3) for k,v in obj['weights'].items()}
    ref={v['id']:v for v in read_csv(OUT/'converted_valid.csv')}
    rows=[r for i,r in enumerate(get_rows(False)[1]) if a.split=='all' or (a.split=='screen')==(i%4==0)]
    conf=dict(args=vars(a),models=info,ids=[r['id'] for r in rows])
    atomic_json(folder/'config.json',conf)
    start=time.monotonic()
    result=[]
    def status():
        state=dict(updated=stamp(),stage='complete' if len(result)==len(rows) else 'validating',
                   config=dict(name=a.name,kind='probe',params=min(v['count'] for v in info.values())),
                   description='同一张验证图依次经过各候选模型。比较通道维度、低清域校正及部署方式。',valid=[],loss=[],
                   step=len(result),steps=len(rows),elapsed=time.monotonic()-start)
        atomic_json(folder/'status.json',state)
        if a.live:atomic_json(PUB,state)
    status()
    for item,(x,y) in zip(rows,get_pairs(rows)):
        idx=item['id']
        row=dict(id=idx,reference=float(ref[idx]['EMA_psnr']),reference_ssim=float(ref[idx]['EMA_ssim']))
        def add(key,sr):
            pair=metrics(y,sr.clamp(0,1).mul(255).round())
            row[key+'_p'],row[key+'_s']=pair.tolist()
        for tag,net in models.items():
            pred=net(x)
            add(tag,pred)
            add(tag+'_bounded',projection(pred,x,.5))
            if a.kernels and tag==next(iter(models)):
                for key,z in solutions(pred,x,kernels):add('dc_'+key,z)
        result.append(row)
        if len(result)%5==0 or len(result)==len(rows):
            avg={k:float(np.mean([r[k] for r in result])) for k in row if k!='id'}
            print(len(result),round(time.monotonic()-start,1),{k:round(avg[k+'_p']-avg['reference'],5) for k in models},flush=True)
            write_rows(folder/'scores.csv',result)
            atomic_json(folder/'means.json',avg)
            status()
    table=[]
    for key in result[0]:
        if key.endswith('_p'):
            dp=np.array([r[key]-r['reference'] for r in result])
            ds=np.array([r[key[:-1]+'s']-r['reference_ssim'] for r in result])
            table.append(dict(name=key[:-2],psnr=avg[key],ssim=avg[key[:-1]+'s'],ds=float(ds.mean()),**stats(dp)))
    write_rows(folder/'summary.csv',table)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--split',choices=['all','screen','hold'],default='screen')
    p.add_argument('--method',choices=['regular','reuse','stream'],default='reuse')
    p.add_argument('--reduction',choices=['none','local','all','cluster'],default='none')
    p.add_argument('--only',nargs='+')
    p.add_argument('--setting',nargs='+',help='name,file,offset[,group,flank]')
    p.add_argument('--kernels')
    p.add_argument('--live',action='store_true')
    evaluate(p.parse_args())
