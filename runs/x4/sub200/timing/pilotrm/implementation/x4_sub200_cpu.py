"""Compare compact layer choices on the same local inputs. CPU, train-only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
import argparse
from x4_sub200_fit import *
from x4_sub200 import CenterConv
def run(a):
    setup()
    torch.set_num_threads(3)
    started=time.monotonic()
    cfg=read(ROOT/'head8a/split.json')
    raw,info=bank()
    ids=cfg['indices'][48:48+a.fit]+cfg['indices'][:12]
    low=torch.tensor(raw[ids,16:80,16:80,:3]).permute(0,3,1,2).float().div_(255).contiguous()
    src=teacher('cpu').core
    n=a.fit
    z=apply(src.to_feat,low)
    models={}
    for k,width,rank in [('tuck',42,20),('center',42,56),('center_w',48,41),('center_r',37,69),('full',23,30)]:
        spec=settings(8,rank,width)
        if rank>30:spec['middle']='center'
        models[k]=build(spec).requires_grad_(False)
    records=[]
    for i,old in enumerate(src.feats):
        expected=apply(old,z)
        goal=expected-z
        for tag,mod in models.items():
            b=mod.core.feats[i]
            feat,res=match(old,b,z[:n],goal[:n])
            fit=approximate(feat,goal[:n],b.mid_conv,old.mid_conv,.002)
            actual=apply(b,z[n:])
            delta=actual-expected[n:]
            item=dict(block=i+1,method=tag,count=count(mod),ffn1=res[0],ffn2=res[1],
                fit=fit,error=float((delta.square().mean()/goal[n:].square().mean()).sqrt()),
                relative=float((delta.square().mean()/expected[n:].square().mean()).sqrt()))
            records.append(item)
            tr.write_rows(ROOT/'local_study.csv',records)
            print(i+1,tag,round(item['relative'],5),round(time.monotonic()-started,1))
        z=expected
    for tag,mod in models.items():
        print(tag,count(mod),np.mean([r['relative'] for r in records if r['method']==tag]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fit',type=int,default=48)
    run(p.parse_args())
