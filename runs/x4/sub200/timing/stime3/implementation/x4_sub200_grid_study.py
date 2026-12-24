"""Measure the loss of interleaved groups versus regular local attention on disjoint Flickr2K training tiles."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
import sys,copy,time,argparse
import torch
from x4_sub200 import ROOT,setup,check,load,build
from x4_four_eval import tr,teacher,stamp
from x4_sub200_grid import install
from x4_sub200_variants import training_only

def alter(net,ps,overlap,flank,groups):
    spec=copy.deepcopy(net.spec)
    depth=len(spec['layers'])
    if type(ps)==int:ps=[ps]
    if type(groups)==int:groups=[groups]
    spec['windows']=[ps[t%len(ps)] for t in range(depth)] if ps else spec['windows']
    spec['overlap']=[overlap]*depth
    spec['flank']=flank
    spec['grid']=[groups[t%len(groups)] for t in range(depth)]
    result=build(spec)
    result.load_state_dict(net.state_dict())
    return install(result,spec['grid'])

@torch.inference_mode()
def run(a):
    setup()
    torch.set_num_threads(a.threads)
    x,gt,idx=training_only(a.n,96,'cpu')
    def measure(net):
        sr=torch.cat([net(t) for t in x.split(2)]).clamp(0,1)
        d=(sr-gt)[...,12:-12,12:-12]
        return -10*torch.log10((d[:,0]*.299+d[:,1]*.587+d[:,2]*.114).square().mean((1,2)))
    ref=measure(teacher('cpu'))
    trials=[('full',None),('f0',([],2,0,1)),('16reg',(16,1,0,1)),('16x2',(16,1,0,2)),
        ('16x4',(16,1,0,4)),('16x5',(16,1,0,5)),('16x6',(16,1,0,6)),
        ('20x2',(20,1,0,2)),('20x4',(20,1,0,4)),('20x5',(20,1,0,5)),('20x6',(20,1,0,6)),
        ('22x4',(22,1,0,4)),('22x5',(22,1,0,5)),('22x6',(22,1,0,6)),('allx2',([],1,0,2)),
        ('allx4',([],1,0,4)),('allx5',([],1,0,5)),('allx6',([],1,0,6)),('16x2o0',(16,0,0,2))]
    info=[]
    for path in a.models:
        net=load(ROOT/path)
        base=measure(net)
        start=time.monotonic()
        for tag,args in trials:
            score=measure(alter(net,*args)) if args else base
            row=dict(path=path,tag=tag,n=len(score),params=check(net),score=float(score.mean()),
                loss=float((ref-score).mean()),cost=float((base-score).mean()),sec=round(time.monotonic()-start,2))
            info.append(row)
            tr.write_rows(ROOT/(a.name+'.csv'),info)
            print(stamp(),path,tag,round(row['loss'],5),round(row['cost'],5),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    p.add_argument('--n',type=int,default=40)
    p.add_argument('--threads',type=int,default=4)
    run(p.parse_args())
