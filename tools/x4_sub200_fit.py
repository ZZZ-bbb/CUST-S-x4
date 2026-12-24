"""Structured block compression from teacher activations, using training tiles only."""
import time,copy,math,argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from x4_four_eval import teacher,read,tr,SHA,stamp
from x4_depth_model import load_depth,DEPTH_ROOT
from x4_sub200 import ROOT,build,settings,setup,count,export,load
from x4_sub200_head import sample,bank

@torch.no_grad()
def apply(layer,x,b=6):
    return torch.cat([layer(v) for v in x.split(b)])

def least_squares(hidden,fc,n):
    """Backward stepwise channel deletion under the activation Gram metric."""
    x=hidden.double()
    mu=x.mean(0)
    x=x-mu
    xx=x.T@x/len(x)
    xx+=xx.diag().mean()*.0004*torch.eye(len(mu),device=x.device)
    xy=xx@fc.weight.double().T
    cov=xx.cpu()
    cross=xy.cpu()
    chosen=torch.arange(len(mu))
    while len(chosen)>n:
        inv=torch.linalg.inv(cov)
        w=inv@cross
        penalty=w.square().sum(1)/inv.diag()
        keep=torch.arange(len(chosen))!=penalty.argmin()
        chosen=chosen[keep]
        cross=cross[keep]
        cov=cov[keep][:,keep]
    p=torch.linalg.solve(cov,cross).to(x.device).T
    q=fc.bias.double()+fc.weight.double()@mu-p@mu[chosen]
    return chosen.to(x.device),p,q

@torch.no_grad()
def shrink_ffn(ref,new,hidden):
    num=new.fc2.in_features
    if num==60:
        new.load_state_dict(ref.state_dict())
        return 0
    selected,w,b=least_squares(hidden,ref.fc2,num)
    new.fc1.weight.copy_(ref.fc1.weight[selected])
    new.fc1.bias.copy_(ref.fc1.bias[selected])
    new.dwconv.depthwise_conv.weight.copy_(ref.dwconv.depthwise_conv.weight[selected])
    new.fc2.weight.copy_(w)
    new.fc2.bias.copy_(b)
    y=ref.fc2(hidden)
    d=new.fc2(hidden[:,selected])-y
    return float((d.square().mean()/y.var()).sqrt())

@torch.no_grad()
def average_gram(acts,goal):
    # Normal equations from 3x3 neighborhoods, with explicit centering for the bias.
    stats=torch.zeros(301,301,device=acts.device,dtype=torch.double)
    for x,t in zip(acts.split(4),goal.split(4)):
        a=F.unfold(x,3,padding=1)
        c=torch.cat([a,t.flatten(2)],1).transpose(1,2).reshape(-1,300)
        c=F.pad(c,(0,1),value=1.)
        stats.addmm_(c.double().T,c.double())
    mean=stats[:-1,-1]/stats[-1,-1]
    gram=stats[:-1,:-1]/stats[-1,-1]-mean[:,None]*mean[None,:]
    return gram.cpu(),mean.cpu()

def center_fit(layer,w,x,xy,lab,xx,mean):
    """CP approximation of the 8 off-center matrices with a full central map."""
    n=layer.reduce.out_channels
    # Initialize by SVD in spatial directions. Alternate directions evenly,
    # then fit all factors in the metric of the input patch covariance.
    mat=w.reshape(30,30,9)
    directions=[0,1,2,3,5,6,7,8]
    u,s,v=torch.linalg.svd(mat[:,:,directions].permute(2,0,1))
    ids=torch.argsort(s.flatten(),descending=True)[:n]
    j,k=ids//30,ids%30
    a=s[j,k].pow(1/3)
    U=nn.Parameter((u[j,:,k]*a[:,None]).T.contiguous())
    V=nn.Parameter((v[j,k]*a[:,None]).contiguous())
    D=nn.Parameter(F.one_hot(torch.tensor(directions)[j],9).double()*a[:,None])
    B=nn.Parameter(mat[:,:,4].contiguous())
    L=torch.linalg.cholesky(xx)
    wt=w@L
    def actual():
        coeff=U@((V[:,:,None]*D[:,None,:]).view(n,-1))
        coeff=coeff.reshape(30,30,9)
        coeff[:,:,4]=coeff[:,:,4]+B
        return coeff.reshape(30,270)
    opt=torch.optim.LBFGS([U,V,D,B],max_iter=300,tolerance_change=1.e-9,tolerance_grad=1.e-10,
        history_size=24,line_search_fn='strong_wolfe')
    def objective():
        opt.zero_grad(set_to_none=True)
        loss=(actual()@L-wt).square().sum()/lab
        loss.backward()
        return loss
    opt.step(objective)
    with torch.no_grad():
        out=actual()
        for target,k in [(layer.reduce,V),(layer.space,D),(layer.mix,U),(layer.center,B)]:
            target.weight.copy_(k.reshape_as(target.weight))
        layer.center.bias.copy_(mean[270:]-out@mean[:270])
        v=layer.reduce.weight.flatten(1)
        real=layer.mix.weight.flatten(1)@((v[:,:,None]*layer.space.weight.flatten(1)[:,None,:]).reshape(n,-1))
        real.view(30,30,9)[:,:,4].add_(layer.center.weight.flatten(1))
        assert torch.allclose(real.cpu().double(),out,atol=1.e-5,rtol=1.e-5)
        err=lab-2*(out*xy).sum()+((out@x)*out).sum()
        return float((err/lab).clamp_min(0).sqrt())

def approximate(acts,goal,layer,orig,reg=.002):
    """Minimize calibrated output error of a Tucker model with a small dense solver."""
    gram,mean=average_gram(acts,goal)
    x=gram[:270,:270]
    cross=gram[270:,:270]
    lab=gram[270:,270:].trace()
    scale=x.trace()/270
    parent=orig.weight.detach().double().flatten(1).cpu()
    xx=x+reg*scale*torch.eye(270)
    xy=cross+reg*scale*parent
    w=torch.linalg.solve(xx,xy.T).T
    if hasattr(layer,'center'):return center_fit(layer,w,x,cross,lab,xx,mean)
    if isinstance(layer,nn.Conv2d):
        with torch.no_grad():
            layer.weight.copy_(w.reshape(30,30,3,3))
            layer.bias.copy_(mean[270:]-w@mean[:270])
        return 0.
    r=layer[0].out_channels
    q=layer[1].out_channels
    # Solve for a PCA output subspace and start the common input basis
    # from the regression kernel, then optimize all three factors jointly.
    left=torch.linalg.eigh(w@xx@w.T)[1][:,-q:].contiguous()
    w3=(left.T@w).view(q,30,9)
    dims=w3.transpose(1,2).reshape(-1,30)
    right=torch.linalg.eigh(dims.T@dims)[1][:,-r:].T.contiguous()
    center=torch.einsum('qij,ri->qrj',w3,right)
    chol=torch.linalg.cholesky(xx)
    wt=w@chol
    params=[nn.Parameter(t.contiguous()) for t in (left,center,right)]
    def actual():
        u,c,v=params
        return (u@c.reshape(q,-1)).view(30,r,9).transpose(1,2).matmul(v).transpose(1,2).reshape(30,270)
    opt=torch.optim.LBFGS(params,max_iter=110,tolerance_change=5.e-10,tolerance_grad=1.e-10,
                          history_size=18,line_search_fn='strong_wolfe')
    def objective():
        opt.zero_grad(set_to_none=True)
        loss=((actual()@chol-wt).square()).sum()/lab
        loss.backward()
        return loss
    opt.step(objective)
    with torch.no_grad():
        out=actual()
        # The tensor formula orders factors output/core/input. Convolutions
        # run from input to output. Check the realized map, even at equal ranks.
        for target,k in zip(layer,reversed(params)):target.weight.copy_(k.reshape_as(target.weight))
        layer[2].bias.copy_(mean[270:]-out@mean[:270])
        err=lab-2*(out*cross).sum()+((out@x)*out).sum()
        real=torch.einsum('oq,qri,rc->oci',layer[2].weight.flatten(1),layer[1].weight.flatten(2),layer[0].weight.flatten(1))
        assert torch.allclose(real.cpu().reshape(30,270).double(),out,atol=1e-5,rtol=1e-5)
        return float((err/lab).clamp_min(0).sqrt())

@torch.no_grad()
def match(old,block,feat,target):
    old_layers=[old.cust.ffn,old.meda.ffn]
    captured=[[],[]]
    def hook(index):
        def inner(layer,inputs,output):
            a=inputs[0].reshape(-1,60)
            captured[index].append(a[::4].contiguous())
        return inner
    handles=[layer.fc2.register_forward_hook(hook(i)) for i,layer in enumerate(old_layers)]
    apply(old,feat)
    for h in handles:h.remove()
    residuals=[]
    for i,(branch,ref) in enumerate(zip((block.cust,block.meda),(old.cust,old.meda))):
        state={k:v for k,v in ref.state_dict().items() if not k.startswith('ffn.')}
        if isinstance(getattr(branch,'lth',None),nn.Identity):
            state={k:v for k,v in state.items() if not k.startswith('lth.')}
        errors=branch.load_state_dict(state,strict=False)
        assert not errors.unexpected_keys and all(k.startswith('ffn.') for k in errors.missing_keys)
        residuals.append(shrink_ffn(ref.ffn,branch.ffn,torch.cat(captured[i])))
    return apply(lambda t:block.meda(block.cust(t),block.patch_size),feat),residuals

def local_fit(mod,x,y,steps,lr,seed):
    if not steps:return
    n=len(x)
    gen=torch.Generator(device=x.device).manual_seed(seed)
    b=4
    mod.train()
    live=copy.deepcopy(mod).requires_grad_(True)
    avg=list(mod.parameters())
    ps=list(live.parameters())
    opt=torch.optim.Adam(ps,lr=lr,betas=(.9,.99),fused=True)
    std=(y-x).std((0,2,3),keepdim=True)
    wt=(std+.2*std.mean()).rsqrt()
    def generate():
        ids=torch.randint(n,(b,),device=x.device,generator=gen)
        return x.index_select(0,ids),y.index_select(0,ids)
    a,t=generate()
    def loss():
        d=live(a)-t
        err=(d*wt)
        # Robust to image-dependent scale and the teacher's discrete assignment switches.
        loss=err.square().mean((1,2,3)).add(1.e-6).sqrt().mean()+.25*err.abs().mean()
        loss.backward()
        return loss.detach()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            ref=loss()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph,stream=stream):
        actual=loss()
    graph.replay()
    assert torch.allclose(actual,ref,rtol=1.e-4)
    for i in range(steps):
        x0,y0=generate()
        a.copy_(x0);t.copy_(y0)
        graph.replay()
        opt.param_groups[0]['lr']=lr*(.08+.92*(.5+.5*math.cos(math.pi*i/steps)))
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg,ps,max(.025,2/(i+2)))
    mod.eval()

def run(args):
    setup()
    start=time.monotonic()
    folder=ROOT/args.name
    folder.mkdir(exist_ok=True)
    decoder=ROOT/args.decoder/'decoder.pt'
    d=torch.load(decoder,map_location='cpu',weights_only=True)
    if args.depth==8:
        source=teacher('cuda')
        assert d['source']==SHA
    else:
        src=DEPTH_ROOT/('sevenplus/ema_006500.pt' if args.depth==7 else 'six01/ema_011000.pt')
        assert d['source']==tr.digest(src)
        source=load_depth(src,'cuda').requires_grad_(False)
    ref=source.core
    spec=settings(args.depth,args.rank,args.width,tail=d['head'])
    spec['windows']=[b.patch_size for b in ref.feats]
    if args.layers:spec['layers']=[list(map(int,k.split(','))) for k in args.layers]
    if args.rank>30:spec['middle']='center'
    if args.windows:spec['windows']=args.windows
    net=build(spec).to('cuda').eval().requires_grad_(False)
    net.core.head.load_state_dict(d['params'])
    net.core.to_feat.load_state_dict(ref.to_feat.state_dict())
    print(stamp(),'starting',spec,'count',count(net),flush=True)
    raw,info=bank()
    split=read(decoder.parent/'split.json')
    ids=split['indices']
    checks=ids[:48]
    sel=ids[48:48+args.fit]
    assert len(sel)==args.fit and set(i//4 for i in checks).isdisjoint(i//4 for i in sel)
    x,gt=sample(raw,sel+checks)
    n=len(sel)
    cfg=dict(args=vars(args),spec=spec,params=count(net),source=d['source'],decoder_sha=tr.digest(decoder),
             fit=sel,development=checks,cache_sha=info['sha'])
    tr.atomic_json(folder/'config.json',cfg)
    true=apply(ref.to_feat,x)
    orig=true
    preds=true
    rows=[]
    def rel(u,v):
        return round(float(((u[n:]-v[n:]).square().mean()/v[n:].square().mean()).sqrt()),6)
    for i,(old,mod) in enumerate(zip(ref.feats,net.core.feats)):
        true=apply(old,true)
        goal=true-preds
        acts,residuals=match(old,mod,preds[:n],goal[:n])
        e=approximate(acts,goal[:n],mod.mid_conv,old.mid_conv,args.ridge)
        before=rel(apply(mod,preds),true)
        local_fit(mod,preds[:n],true[:n],args.steps,args.lr,2503+i)
        preds=apply(mod,preds)
        assert torch.isfinite(preds).all()
        result=dict(stage=i+1,ffn=residuals,mid=e,before=before,after=rel(preds,true),sec=round(time.monotonic()-start,2))
        rows.append(result)
        print(stamp(),result,flush=True)
        tr.atomic_json(folder/'blocks.json',rows)
    export(net,folder/'initial.pt',source=d['source'],decoder=tr.digest(decoder),calibration=tr.digest(folder/'config.json'))
    test=load(folder/'initial.pt','cuda').eval().requires_grad_(False)
    assert torch.equal(test(x[:2]),net(x[:2]))
    def score(y):
        err=(y-gt[n:])[...,12:-12,12:-12]
        residual=.299*err[:,0]+.587*err[:,1]+.114*err[:,2]
        return -10*residual.square().mean((1,2)).log10()
    yh=apply(source,x[n:])
    yp=apply(test,x[n:])
    refscore=score(yh)
    out=score(yp)
    record=dict(delta=float((out-refscore).mean()),base=float(refscore.mean()),score=float(out.mean()),n=len(checks),
        dataset='DIV2K development on disjoint training crops, no validation or test images',sha=tr.digest(folder/'initial.pt'))
    tr.atomic_json(folder/'train_check.json',record)
    print(stamp(),record,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--decoder',default='head8a')
    p.add_argument('--depth',type=int,default=8)
    p.add_argument('--width',type=int,default=42)
    p.add_argument('--rank',type=int,default=20)
    p.add_argument('--fit',type=int,default=160)
    p.add_argument('--steps',type=int,default=1250)
    p.add_argument('--lr',type=float,default=.00045)
    p.add_argument('--ridge',type=float,default=.001)
    p.add_argument('--layers',nargs='+')
    p.add_argument('--windows',nargs='+',type=int)
    run(p.parse_args())
