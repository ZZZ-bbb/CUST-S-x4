"""Check thin MEDA factors on validation crops or full images."""
import time
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from x4_compact_spectrum import OUT,read,compress,size,setup,count
from x4_compact_windows import BUDGETS,saved_flops,meda_flops
from x4_compact import PATCHES
from x4_compact_probe import projection
from train_x4 import get_rows,get_pair,write_rows,metrics,atomic_json,digest
from train_x4_compact import PUB,stamp
import math


def candidate_ranks():
    def tune(q,v):return list(map(list,zip(q,v)))
    return {'r16':[[16,16]]*8,
            'mixed':tune([9,12,17,17,17,17,16,15],[10,14,19,19,19,20,19,16]),
            'mix2':tune([8,12,18,16,17,17,16,16],[12,14,18,18,18,20,20,16]),
            'moreq':[[18,14]]*8,'morev':[[14,18]]*8,'r15':[[15,15]]*8,'r12':[[12,12]]*8,
            'r20':[[20,20]]*8,'r24':[[24,24]]*8}


def ops(sizes,ranks):
    data={}
    for h,w in BUDGETS:
        spent=0
        for p,(rq,rv) in zip(sizes,ranks):
            n=math.ceil((h-2)/(p-2))*math.ceil((w-2)/(p-2))*p*p
            spent+=n*2*(30*(30+2*rq+2*rv+60)+9*30+p*p*(rq+rv))
        reference=sum(meda_flops(h,w,p) for p in PATCHES)+saved_flops(h,w)
        data[f'{h}x{w}']=(spent-reference)/1e9
    return data


@torch.inference_mode()
def main(a):
    setup()
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    baseline,stat,meta=read(a.calibration)
    sizes=meta['sizes']
    cases=candidate_ranks()
    nets={'base':copy.deepcopy(baseline).to(a.device)}
    configs={}
    for k in a.only:
        ranks=cases[k]
        net=compress(copy.deepcopy(baseline),stat,ranks).eval().to(a.device)
        configs[k]=dict(rank=ranks,params=count(net),extra_GFlops=ops(sizes,ranks))
        assert size(ranks)==count(net)
        print(k,size(ranks),round(configs[k]['extra_GFlops']['192x320'],3),flush=True)
        nets[k]=net
    rows=get_rows(False)[1][::a.stride]
    conf=dict(settings=vars(a),ids=[q['id'] for q in rows],calibration=meta['stats_sha'],model=meta['sha'],modes=configs)
    atomic_json(folder/'config.json',conf)
    table=[]
    start=time.monotonic()
    for item in rows:
        lr,hr=get_pair(item,False)
        if a.crop:
            # Center crops are an initial diagnostic, never used for full-image reporting.
            h,w=lr.shape[:2]
            h0,w0=(h-a.crop)//2,(w-a.crop)//2
            lr=lr[h0:h0+a.crop,w0:w0+a.crop]
            hr=hr[4*h0:4*(h0+a.crop),4*w0:4*(w0+a.crop)]
        x,y=[torch.from_numpy(q.copy()).permute(2,0,1)[None].to(a.device) for q in (lr,hr)]
        x=x.float()/255.
        row=dict(id=item['id'])
        for k,net in nets.items():
            cur=net(x)
            if a.project:cur=projection(cur,x,.5)
            row[k+'_p'],row[k+'_s']=metrics(y,cur.clamp(0,1).mul(255).round()).tolist()
        table.append(row)
        if len(table)%4==0 or len(table)==len(rows):
            avg={k:float(np.mean([r[k] for r in table])) for k in row if k!='id'}
            print(len(table),round(time.monotonic()-start,1),{k:round(v-avg['base_p'],6) for k,v in avg.items() if k.endswith('_p')},flush=True)
            atomic_json(folder/'means.json',avg)
            write_rows(folder/'scores.csv',table)
            if a.live:
                info=dict(updated=stamp(),stage='complete' if len(rows)==len(table) else 'validating',
                          step=len(table),steps=len(rows),valid=[],loss=[],elapsed=time.monotonic()-start,
                          description='测试校准后的低秩注意力。每个位置保留查询、键、值，降低内部通道维数。',
                          config=dict(name=a.name,kind='probe',params=configs[a.only[0]]['params']))
                atomic_json(folder/'status.json',info)
                atomic_json(PUB,info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--calibration',default='spec01')
    p.add_argument('--device',default='cpu')
    p.add_argument('--only',nargs='+',default=list(candidate_ranks()))
    p.add_argument('--crop',type=int,default=80)
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--live',action='store_true')
    p.add_argument('--project',action='store_true')
    main(p.parse_args())
