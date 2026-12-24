"""Time and fit dense residual convolutions after local FFN removal.

The quantifiable budget includes the complete dense 3x3 filters. Calibration
only sees a dedicated set of DIV2K training activations. The original
student computes the global attention with its actual shared group labels.
"""
import argparse,copy,time
from pathlib import Path
import torch
from torch import nn
from x4_sub200 import ROOT,setup,check,export
from x4_sub200_transition import expanded
from x4_sub200_hybrid import load,build
from x4_four_eval import tr,teacher,stamp
from x4_compact_speed import latency

R3='r3/ema_050000.pt'
H='dhsh/initial.pt'

def cases():
    # variant name, original weights, omitted local FFNs / LTH, CP layers kept, assignments
    for off in ['25','235','1235']:
        for schedule,route in [('two','11115055'),('three','11144077')]:
            yield 'seven'+schedule+off,H,'15',off,'',route
    yield 'seven6',H,'157','5','','11115055'
    yield 'seven7',H,'157','25','','11115055'
    yield 'seven8',H,'157','235','','11144077'
    for name,routing in [('a','11115555'),('b','11115577')]:
        for count,ffn,lth,cp in [('1','123457','235',''),('2','123457','1235',''),
            ('3','1234567','25',''),('4','1234567','235',''),('5','1234567','1235',''),
            ('6','12357','1235','4'),('7','12357','235','46')]:
            yield 'full'+name+count,R3,ffn,lth,cp,routing

def make(src,ffn,lth,cp,routes):
    q=copy.deepcopy(src.spec)
    q['no_window_ffn']=list(map(int,ffn))
    q['no_lth']=sorted(set(map(int,lth))|set(q.get('no_lth',[])))
    q['routes']=list(map(int,routes))
    for j,k in enumerate(q['layers'],1):
        if str(j) not in cp:k[2:]=[30,30]
        else:assert str(j) not in ffn+lth
    net=build(q).requires_grad_(False)
    former=src.state_dict()
    for key,param in net.state_dict().items():
        if key in former:param.copy_(former[key])
        else:assert '.mid_conv.' in key
    for a,b in zip(src.core.feats,net.core.feats):
        if isinstance(b.mid_conv,nn.Conv2d):
            w,bias=expanded(a.mid_conv)
            b.mid_conv.weight.copy_(w)
            b.mid_conv.bias.copy_(bias)
    assert check(net)<200000
    return net

@torch.no_grad()
def screen(a):
    setup()
    torch.manual_seed(75459)
    sources={p:load(ROOT/p) for p in (R3,H)}
    models={'parent':teacher('cuda')}
    records={}
    for name,source,*args in cases():
        net=make(sources[source],*args)
        models[name]=net.cuda()
        records[name]=dict(n=check(net),spec=net.spec,init=source,source=tr.digest(ROOT/source))
    from train_x4_sub200 import publish
    items=[]
    for j,(h,w) in enumerate([(180,320),(270,480)]):
        if a.live:
            publish(name=a.name,stage='development',step=j,steps=2,unit=' 组',title='原生 PyTorch 结构测速',
                description='用双边原生 PyTorch 比较稠密卷积与局部前馈层的速度。输入是合成张量，正式结果用实际图片交错测速。')
        stats=latency(models,[(h,w)],a.rounds)[f'{h}x{w}']
        for k,r in stats.items():
            items.append(dict(name=k,output=h*4,n=check(models[k]),fps=1000./r['ms'],ms=r['ms'],gain=100*(stats['parent']['ms']/r['ms']-1)))
        tr.write_rows(ROOT/(a.name+'.csv'),items)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(notes='Native synthetic timing only. Candidates before calibration.',
        models=records,device=torch.cuda.get_device_name(),rounds=a.rounds,measurements=items))
    if a.live:
        publish(name=a.name,stage='development',step=2,steps=2,unit=' 组',title='原生 PyTorch 结构测速',
                description='合成张量测速完成。')

@torch.no_grad()
def calibrate(a):
    from x4_sub200_retarget import paired
    from x4_sub200_branches import full_refit,apply
    setup()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    chosen={k:(s,other) for k,s,*other in cases()}
    source,settings=chosen[a.calibrate]
    src=load(ROOT/source).requires_grad_(False)
    out=make(src,*settings)
    n=a.fit
    low,high,data=paired(n,a.diagnostic,a.side,a.seed)
    assert len(set(data['source_ids']))==n+a.diagnostic and all(1<=x<=800 for x in data['source_ids'])
    folder=ROOT/a.name
    folder.mkdir(exist_ok=False)
    cfg=dict(operation='fold',init=source,source=tr.digest(ROOT/source),parameters=check(out),spec=out.spec,
        sample=data,args=vars(a),code=tr.digest(Path(__file__)))
    tr.atomic_json(folder/'config.json',cfg)
    sites=sorted(set(out.spec['no_window_ffn'])|set(map(int,settings[1])))
    # Capture teacher activations without changing the routing or residual paths.
    buffers={i:([],[]) for i in sites}
    hooks=[]
    for i in sites:
        b=src.core.feats[i-1]
        assert isinstance(out.core.feats[i-1].mid_conv,nn.Conv2d)
        def before(_module,inputs,ix=i):buffers[ix][0].append(inputs[0].detach().clone())
        def after(_module,inputs,result,ix=i):buffers[ix][1].append(result.detach().clone())
        hooks.append(b.meda.register_forward_pre_hook(before))
        hooks.append(b.mid_conv.register_forward_hook(after))
    try:apply(src.core.encode,low,b=3)
    finally:
        for h in hooks:h.remove()
    p=out.core.feats[0].patch_size
    assert all(b.patch_size==p for b in out.core.feats)
    diagnostic=[]
    for i in sites:
        pre,target=map(torch.cat,buffers.pop(i))
        assert len(pre)==len(target)==n+a.diagnostic
        old=src.core.feats[i-1]
        b=out.core.feats[i-1]
        acts=apply(lambda x:b.meda(x,p),pre,b=3)
        unc=apply(b.mid_conv,acts[n:])
        b.mid_conv=full_refit(acts[:n],target[:n],old.mid_conv,a.reg)
        cal=apply(b.mid_conv,acts[n:])
        denom=target[n:].norm()
        row=dict(layer=i,initial=float((unc-target[n:]).norm()/denom),fit=float((cal-target[n:]).norm()/denom))
        diagnostic.append(row)
        print(stamp(),'fit',row,flush=True)
    def score(net):
        y=apply(net,low[n:],b=2).clamp(0,1)
        e=(y-high)[...,12:-12,12:-12]
        r=e[:,0]*.299+e[:,1]*.587+e[:,2]*.114
        return float((-10.*torch.log10(r.square().mean((1,2)))).mean())
    test=dict(source=score(src),calibrated=score(out))
    assert check(out)==cfg['parameters']<200000
    dest=folder/'initial.pt'
    export(out,dest,source=cfg['source'],calibration=tr.digest(folder/'config.json'))
    saved=load(dest)
    assert all(torch.equal(v,saved.state_dict()[k]) for k,v in out.state_dict().items())
    tr.atomic_json(folder/'check.json',dict(sha=tr.digest(dest),source=cfg['source'],diagnostics=diagnostic,
        training_holdout=test,params=check(saved)))
    print(stamp(),check(saved),test,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--calibrate',choices=[k[0] for k in cases()])
    p.add_argument('--fit',type=int,default=144)
    p.add_argument('--diagnostic',type=int,default=24)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--side',type=int,default=64)
    p.add_argument('--reg',type=float,default=.002)
    p.add_argument('--seed',type=int,default=54869)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--live',action='store_true')
    a=p.parse_args()
    assert a.name.isidentifier()
    if a.calibrate:calibrate(a)
    else:screen(a)
