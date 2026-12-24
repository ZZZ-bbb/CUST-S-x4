"""Estimate plain PyTorch throughput of additional sub-200K designs.
Only time the structural options, without using them to report image quality.
Every measured eager implementation excludes the optional custom CUDA kernels.
"""
import argparse,copy
import torch
from x4_sub200 import ROOT,setup,check
from x4_sub200_hybrid import build,load
from x4_four_eval import teacher,tr,stamp
from x4_compact_speed import latency

H='dhsh/initial.pt'
S='tst21/initial.pt'
R='c3p/initial.pt'
def cases():
    yield 'six',S,{}
    yield 'full',R,{}
    yield 'seven',H,{}
    for name,routes in [('last','11115055'),('four','11144044'),('early','11111011')]:
        yield name,H,dict(routes=routes)
    for cut in (1,2,3,4):
        for name,routes in [('two','11115055'),('one','11111011')]:
            yield name+str(cut),H,dict(routes=routes,absent=[5,2,3,1][:cut])
    for j in [2,3,7]:
        yield 'global'+str(j),H,dict(routes='11115055',no_global=[j])
    for q in (0,1,2):
        yield 'w'+str(q),H,dict(routes='11115055',absent=[5,2][:q],no_local=[1])
        yield 'ff'+str(q),H,dict(routes='11115055',absent=[5,2][:q],no_ffn=[1,5])
    for q in [2,4]:
        yield 'grp'+str(q),H,dict(routes='11115055',absent=[5,2,3,1][:q],no_global=[2])
    yield 'rlth',R,dict(absent=[1,2,3,5])
    yield 'rlocal',R,dict(absent=[1,2,3,5],no_local=[1,2])
    yield 'rffn',R,dict(absent=[1,2,3,5],no_ffn=[1,5])
    yield 'rglobal',R,dict(absent=[1,2,3,5],no_global=[2,4])

def candidate(source,routes=None,absent=(),no_global=(),no_local=(),no_ffn=()):
    q=copy.deepcopy(source.spec)
    if routes:q['routes']=list(map(int,routes))
    if absent:q['no_lth']=sorted(set(q['no_lth']).union(absent))
    for ix in no_global:
        assert ix not in q['routes']
        q['routes'][ix-1]=0
        q['branches'][ix-1]='FA'
    for ix in no_local:
        q['branches'][ix-1]='AF'
        q['partition'][ix-1]='full'
    if no_ffn:q['no_window_ffn']=list(no_ffn)
    net=build(q)
    original=source.state_dict()
    net.load_state_dict({k:original[k] for k in net.state_dict()},strict=True)
    assert check(net)<=check(source)<200000
    return net

@torch.no_grad()
def run(a):
    setup()
    torch.manual_seed(168695)
    src={p:load(ROOT/p) for p in (H,S,R)}
    table={'parent':teacher('cuda')}
    specs={}
    for name,path,settings in cases():
        assert name not in table
        net=candidate(src[path],**settings)
        specs[name]=dict(source=path,sha=tr.digest(ROOT/path),args=settings,spec=net.spec)
        table[name]=net.cuda()
    frames=[(180,320),(270,480)]
    x=torch.rand(1,3,97,105,device='cuda')
    for model in table.values():
        y=model(x)
        assert y.shape==(1,3,388,420) and torch.isfinite(y).all()
    print(stamp(),'loaded',len(table),flush=True)
    rows=[]
    def publish(step):
        if not a.live:return
        from train_x4_sub200 import publish as show
        show(name=a.name,stage='development',step=step,steps=2,unit=' 组',title='原生 PyTorch 对照',
             description='两边都不加载自定义 CUDA 算子。在两档尺寸下筛选结构。实际速度和画质以同一权重复测为准。')
    publish(0)
    result={}
    for i,frame in enumerate(frames):
        key='%dx%d'%frame
        values=latency(table,[frame],a.rounds)[key]
        result[key]=values
        for tag,info in values.items():
            row=dict(name=tag,output=frame[0]*4,n=check(table[tag]),ms=info['ms'],fps=1000./info['ms'],
                gain=100*(values['parent']['ms']/info['ms']-1))
            rows.append(row)
        tr.write_rows(ROOT/(a.name+'.csv'),rows)
        publish(i+1)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(device=torch.cuda.get_device_name(),models=specs,
        rounds=a.rounds,shape_metrics=result,measurements=rows,
        note='Timing only. Uniform synthetic shapes. No pretrained scores are claimed for ablated models.'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--live',action='store_true')
    a=p.parse_args()
    assert a.name.isidentifier()
    run(a)
