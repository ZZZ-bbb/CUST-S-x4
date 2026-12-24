"""Independent layer-wise retargeting of the calibrated eight-block parent, on CPU."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
from x4_sub200_fit import *

def run(a):
    setup()
    torch.set_num_threads(4)
    start=time.monotonic()
    folder=ROOT/a.name
    folder.mkdir(exist_ok=True)
    data=ROOT/a.decoder
    if a.depth==8:
        teacher8=teacher('cpu')
        source=SHA
    else:
        path=DEPTH_ROOT/('sevenplus/ema_006500.pt' if a.depth==7 else 'six01/ema_011000.pt')
        teacher8=load_depth(path,'cpu').requires_grad_(False)
        source=tr.digest(path)
    ref=teacher8.core
    file=data/'decoder.pt'
    d=torch.load(file,weights_only=True,map_location='cpu')
    assert d['source']==source
    spec=settings(a.depth,a.rank,a.width,d['head'])
    spec['windows']=[v.patch_size for v in ref.feats]
    if a.rank>30:spec['middle']='center'
    if a.layers:spec['layers']=[list(map(int,k.split(','))) for k in a.layers]
    if a.windows:spec['windows']=a.windows
    spec['flank']=a.flank
    if a.no_lth:spec['no_lth']=a.no_lth
    if a.overlap:
        spec['overlap']=a.overlap*a.depth if len(a.overlap)==1 else a.overlap
    assert len(spec['layers'])==a.depth and a.flank in (0,8,16)
    model=build(spec).requires_grad_(False)
    assert count(model)<200000
    print(stamp(),'CPU direct',count(model),spec,flush=True)
    model.core.head.load_state_dict(d['params'])
    model.core.to_feat.load_state_dict(ref.to_feat.state_dict())
    raw,info=bank()
    ids=read(data/'split.json')['indices']
    idx=ids[48:48+a.fit]+ids[:48]
    n=a.fit
    assert set(i//4 for i in idx[:n]).isdisjoint(i//4 for i in idx[n:])
    cfg=dict(args=vars(a),selected=idx,features_from=source,source=d['source'],spec=spec,decoder_sha=tr.digest(file),cache_sha=info['sha'])
    tr.atomic_json(folder/'config.json',cfg)
    q=torch.tensor(raw[idx,16:80,16:80]).float().div_(255.)
    x=q[...,:3].permute(0,3,1,2).contiguous()
    high=q[n:,:,:,3:].reshape(48,64,64,4,4,3).permute(0,5,1,3,2,4).reshape(48,3,256,256)
    z=apply(ref.to_feat,x)
    u=z
    logs=[]
    for i,(mod,old) in enumerate(zip(model.core.feats,ref.feats)):
        true=apply(old,z)
        if a.mix==0:
            a1=z[:n]
            target=true[:n]-a1
        else:
            a1=torch.cat([z[:n],u[:n]])
            target=torch.cat([true[:n]-z[:n],true[:n]*a.mix+(1-a.mix)*apply(old,u[:n])-u[:n]])
        if a.identity:
            assert a.rank==30 and a.width==60 and not a.windows and not a.layers and a.flank==16
            mod.load_state_dict(old.state_dict())
            res=[0.,0.]
            fit=0.
        else:
            feat,res=match(old,mod,a1,target)
            fit=approximate(feat,target,mod.mid_conv,old.mid_conv,a.ridge)
        one=apply(mod,z[n:])
        u=apply(mod,u)
        def change(v):return float(((v-true[n:]).square().mean()/true[n:].square().mean()).sqrt())
        row=dict(index=i+1,ffn=res,mid=fit,single=change(one),full=change(u[n:]),sec=round(time.monotonic()-start,2))
        logs.append(row)
        print(stamp(),row,flush=True)
        tr.atomic_json(folder/'blocks.json',logs)
        z=true
    export(model,folder/'initial.pt',source=source,decoder=tr.digest(file),calibration=tr.digest(folder/'config.json'))
    test=load(folder/'initial.pt').requires_grad_(False)
    assert torch.equal(test(x[:2]),model(x[:2]))
    def score(y):
        err=(y-high)[...,12:-12,12:-12]
        return -10*(.299*err[:,0]+.587*err[:,1]+.114*err[:,2]).square().mean((1,2)).log10()
    baseline=score(apply(teacher8,x[n:]))
    y=score(apply(test,x[n:]))
    record=dict(delta=float((y-baseline).mean()),base=float(baseline.mean()),score=float(y.mean()),n=len(y),
        params=count(model),sha=tr.digest(folder/'initial.pt'),source=source,depth=a.depth,dataset='DIV2K training, disjoint held-out tiles')
    print(stamp(),record,flush=True)
    tr.atomic_json(folder/'train_check.json',record)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--decoder',default='head8a')
    p.add_argument('--depth',type=int,default=8,choices=[6,7,8])
    p.add_argument('--identity',action='store_true')
    p.add_argument('--flank',type=int,default=16)
    p.add_argument('--overlap',type=int,nargs='+')
    p.add_argument('--no-lth',type=int,nargs='+')
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--rank',type=int,default=41)
    p.add_argument('--fit',type=int,default=128)
    p.add_argument('--ridge',type=float,default=.002)
    p.add_argument('--mix',type=float,default=.65)
    p.add_argument('--layers',nargs='+')
    p.add_argument('--windows',nargs='+',type=int)
    run(p.parse_args())
