"""Inference ablations. DIV2K validation only. No benchmark data or test labels."""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from train_x4 import get_rows, get_pair, write_rows, atomic_json, metrics, digest
from x4_compact import OUT, load, setup, PATCHES, count
from train_x4_compact import teacher, PUB, stamp
from x4_benchmark_graphene import flip_pad


def settings(model,gs=10,offset=0):
    for b,size in zip(model.feats,PATCHES):
        b.cust.attn.group_size=gs
        b.patch_size=size+offset


def correct(pred,x,alpha):
    down=F.interpolate(pred,scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
    r=F.interpolate(x-down,scale_factor=4.,mode='bicubic',align_corners=False)
    return pred+alpha*r


def get_pairs(rows):
    for r in rows:
        low,high=get_pair(r,False)
        x,y=[torch.from_numpy(a.copy()).permute(2,0,1)[None].cuda() for a in (low,high)]
        yield x.float()/255,y


@torch.no_grad()
def evaluate(args):
    setup()
    start=time.monotonic()
    rows=get_rows(False)[1][args.offset::args.stride]
    model=load(OUT/args.weight,'cuda')
    if args.deploy:
        from x4_compact_fast import deploy
        model=deploy(model,args.deploy)
    choices=[tuple(map(int,k.split(','))) for k in args.setting]
    assert min(g for g,o in choices)>=2 and min(o for g,o in choices)>=-6
    if args.graphene:
        g=teacher(64)
    table=[]
    folder=OUT/args.name
    folder.mkdir(parents=True,exist_ok=True)
    cfg=dict(vars(args),ids=[r['id'] for r in rows],sha=digest(OUT/args.weight))
    atomic_json(folder/'config.json',cfg)
    def announce(done):
        if not args.live:return
        status=dict(stage='complete' if len(table)==len(rows) else 'validating',step=len(table),steps=len(rows),
                    updated=stamp(),elapsed=time.monotonic()-start,valid=[],loss=[],
                    config=dict(name=args.name,params=count(model),batch=1,patch='整图',kind='probe'),
                    description='在 DIV2K 验证图上逐一核对注意力窗口范围与精度，不使用五套测试集。')
        atomic_json(PUB,status)
        atomic_json(folder/'status.json',status)
    announce(0)
    for r,(x,y) in zip(rows,get_pairs(rows)):
        rec={'id':r['id']}
        def test(tag,pred):
            vals=metrics(y,pred.clamp(0,1).mul(255).round())
            rec[tag+'_p'],rec[tag+'_s']=vals.tolist()
        if args.graphene:
            z=g(flip_pad(x,16))[...,:y.shape[2],:y.shape[3]]
            test('graphene',z)
        for gs,off in choices:
            tag='g'+str(gs)+'o'+str(off)
            settings(model,gs,off)
            # Reflect padding in the original formula requires pad < input.
            h,w=x.shape[-2:]
            if any((-n)%(gs*8)>=n for n in (h,w)):
                raise ValueError((r['id'],gs,h,w))
            pred=model(x)
            test(tag,pred)
            if (gs,off)==choices[0]:
                for a in args.correction:
                    test('bp'+str(a),correct(pred,x,a))
        table.append(rec)
        if len(table)%5==0 or len(table)==len(rows):
            write_rows(folder/'scores.csv',table)
            vals={k:float(np.mean([t[k] for t in table])) for k in rec if k!='id'}
            atomic_json(folder/'means.json',vals)
            announce(len(table))
            print(len(table),round(time.monotonic()-start,1),{k:round(v,5) for k,v in vals.items() if k.endswith('_p')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--weight',default='converted.pt')
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--setting',nargs='+',default=['10,0','8,0','12,0','14,0','16,0','10,-2','10,2','10,4','10,8'])
    p.add_argument('--correction',nargs='+',type=float,default=[.25,.5,1.,1.5])
    p.add_argument('--graphene',action='store_true')
    p.add_argument('--deploy',choices=['packed','local','sdpa'])
    p.add_argument('--live',action='store_true')
    evaluate(p.parse_args())
