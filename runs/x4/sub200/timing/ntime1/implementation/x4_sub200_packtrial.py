"""Check and benchmark 16x16 fused packing on the deployment layouts."""
import argparse,copy
from pathlib import Path
import numpy as np
import torch
from x4_sub200 import ROOT,setup
from x4_sub200_hybrid import load,Fast
from x4_sub200_tune import reference_fast
from x4_sub200_fast import geometry,kernels
from x4_sub200_partition import column_layout
from x4_four_eval import tr,stamp
from x4_compact_speed import bench,latency
import x4_sub200_cuda as lib
import x4_sub200_routes_fast as router

def compile_extra(device):
    # This process owns the temporary trial module. The original kernels
    # remain resident and are also used for the timing reference.
    path=lib.SOURCE
    try:
        lib.SOURCE=path.with_name('x4_sub200_pack16.cu')
        return lib.Kernels(device)
    finally:lib.SOURCE=path

def run_kernel(trial,kind,inputs):
    length,side=inputs[-2:]
    assert side==16 and length%256==0
    threads=length*8 if kind=='reg' else length*16//int(kind)
    trial('pack'+kind,threads,*inputs[:-1])

class Alternative:
    def __init__(self,net,cu,trial,kind):
        self.net,self.cu,self.trial,self.kind=net,cu,trial,kind
    def launch(self,name,threads,*args,**kw):
        if name=='patch_pack' and args[-1]==16:
            return run_kernel(self.trial,self.kind,args)
        return self.cu(name,threads,*args,**kw)
    def __call__(self,x):
        orig=router.kernels
        try:
            router.kernels=lambda device:self.launch
            return self.net(x)
        finally:router.kernels=orig

@torch.no_grad()
def study(a):
    setup()
    torch.manual_seed(708133)
    device=torch.device('cuda',torch.cuda.current_device())
    cu=kernels(device)
    trial=compile_extra(device)
    kinds=['2','4','8','16','reg']
    table=[]
    for h,w,ov,col in [(49,60,0,True),(180,320,0,False),(180,320,1,True),(270,480,1,False),(270,480,1,True)]:
        total=h*w
        src,take,sc=(column_layout if col else geometry)(h,w,16,device,ov)
        n=len(src)
        def rand(*dims):return torch.randn(*dims,device=device)
        inputs=[rand(total,108),src,rand(24,6),rand(30,1,3,3),rand(30)]
        def memory():return [rand(3,n,24),rand(n,30)]
        ref=memory()
        baseline=[*inputs,*ref,n,16]
        ref_fn=lambda:cu('patch_pack',n*32,*baseline)
        ref_fn()
        b=bench(ref_fn,inner=14,rounds=9)
        for kind in kinds:
            output=memory()
            t=[*inputs,*output,n,16]
            call=lambda:run_kernel(trial,kind,t)
            call()
            errors=[float((v-r).abs().max()) for v,r in zip(output,ref)]
            assert errors==[0.,0.],(kind,errors)
            use=bench(call,inner=14,rounds=9)
            table.append(dict(h=h,w=w,overlap=ov,transposed=col,kind=kind,base=b['ms'],candidate=use['ms'],
                reduction=100*(1-use['ms']/b['ms']),size=n))
            tr.write_rows(ROOT/(a.name+'.csv'),table)
    def benefit(k):return np.mean([r['reduction'] for r in table if r['h']>=180 and r['kind']==k])
    chosen=sorted(kinds,key=benefit,reverse=True)
    print(stamp(),'reduction %',[(k,round(benefit(k),2)) for k in chosen],flush=True)
    data={}
    for model in a.models:
        m=Fast(load(ROOT/model,device))
        assert isinstance(m,router.RoutedFast)
        options={kind:Alternative(m,cu,trial,kind) for kind in chosen[:2]}
        for h,w in [(43,79),(71,121),(180,320),(270,480)]:
            x=torch.rand(1,3,h,w,device=device)
            old=m(x)
            for key,v in options.items():
                now=v(x)
                assert torch.equal(old,now),(model,key,float((now-old).abs().max()))
        allmodels=dict(parent=reference_fast(),baseline=m,**options)
        times=latency(allmodels,[(180,320),(270,480)],a.rounds)
        data[model]=dict(sha=tr.digest(ROOT/model),times=times)
        for size,d in times.items():
            print(model,size,'matched %',[(key,round(100*(d['parent']['ms']/v['ms']-1),2)) for key,v in d.items()],flush=True)
    tr.atomic_json(ROOT/(a.name+'.json'),dict(choices=chosen,times=data,records=table,
        kernel=tr.digest(Path(__file__).with_name('x4_sub200_pack16.cu'))))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('models',nargs='+')
    p.add_argument('--rounds',type=int,default=9)
    args=p.parse_args()
    assert args.name.isidentifier()
    study(args)
