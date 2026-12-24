"""An algebraic, equal-size CUST control for the already-locked student.

No fitting or parameter search. The control preserves the original CUST windows,
groups, cluster selection, and skip path. Comparing at 296,013 independent
scalars rules out a mismatch in the parameter budget. The control is used for
auditing only. It is not a second checkpoint in the student or inference ZIP.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import torch
from torch import nn
from torch.nn import functional as F

from x4_compact import OUT, PATCHES, count, compact, setup, from_ema
from x4_compact_fast import deploy, load_deploy
from x4_compact_affine import ReducedLayerNorm, reduce_cluster
from x4_compact_share import sharing
from x4_compact_speed import latency
from x4_compact_benchmark import paired
from x4_cust_dino import SHA
from x4_benchmark import SIZE, check_manifest, load_images, scores, tensor
from train_x4 import MAN, atomic_json, digest, read_csv, write_rows

FOLDER=OUT/'matched_control'


class UnitProjection(nn.Module):
    """Q and V carry x[0] through identities. Only K learns the first column."""
    def __init__(self,w,b):
        super().__init__()
        assert w.shape==(90,29) and b.shape==(30,)
        self.tail=nn.Parameter(w[:,1:].contiguous().clone())
        self.k0=nn.Parameter(w[30:60,0].contiguous().clone())
        self.q_bias=nn.Parameter(b.clone())
    def forward(self,x):
        first=F.pad(self.k0,(30,30),value=1)
        w=torch.cat((first[:,None],self.tail),1)
        return F.linear(x,w,F.pad(self.q_bias,(0,60)))


@torch.no_grad()
def fold_full_local(block):
    norm=block.norm1.norm
    att=block.attn
    assert att.qkv.bias is None and att.proj.bias is None and att.pe.groups==30
    # Fold the affine LayerNorm into all linear maps. Remove the last input
    # column using the exact zero-mean constraint, then cancel K's constant
    # under the softmax and shift V's constant to the positional bias.
    def coeff(weight):
        w=weight*norm.weight
        return w[:,:-1]-w[:,-1:],weight@norm.bias
    w,b=coeff(att.qkv.weight)
    gate=nn.Linear(29,30).to(w)
    gw,gb=coeff(att.gate.weight)
    gate.weight.copy_(gw)
    gate.bias.copy_(gb+att.gate.bias)
    att.gate=gate
    # Let a,c be the first column of Q and V, respectively. Transform
    # Q'=Q/a, K'=K*a, V'=V/c, PE'(Q')=PE(Q)/c, and O'=O*diag(c).
    # Neither a nor c is retained after conversion.
    a=w[:30,0].clone()
    c=w[60:,0].clone()
    assert min(a.abs().min(),c.abs().min())>1e-8
    w[:30].div_(a[:,None])
    w[30:60].mul_(a[:,None])
    w[60:].div_(c[:,None])
    assert (w[:30,0]==1).all() and (w[60:,0]==1).all()
    att.qkv=UnitProjection(w,b[:30]/a)
    att.pe.weight.mul_((a/c)[:,None,None,None])
    att.pe.bias.copy_((att.pe.bias+b[60:])/c)
    att.proj.weight.mul_(c[None,:])
    final=block.lth.error_refiner[-1]
    scale=block.lth.scale.reshape(-1)
    final.weight.mul_(scale[:,None,None,None])
    final.bias.mul_(scale)
    del block.lth.scale
    block.lth.scale=1.
    block.norm1.norm=ReducedLayerNorm(30,eps=norm.eps,elementwise_affine=False)


@torch.no_grad()
def baseline():
    m=deploy(compact(from_ema().double()))
    for b in m.feats:
        reduce_cluster(b.cust,True)
        fold_full_local(b.meda)
    sharing(m,'stream')
    assert [b.patch_size for b in m.feats]==PATCHES
    assert all(b.cust.attn.group_size==10 and getattr(b.cust.attn,'flank',32)==32 for b in m.feats)
    assert count(m)==sum(v.numel() for v in m.state_dict().values())==296013
    assert not list(m.buffers())
    return m.eval()


def fingerprint(model):
    h=sha256()
    for k,t in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(str(t.shape).encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def verify():
    setup()
    folder=FOLDER
    folder.mkdir(exist_ok=True)
    orig=from_ema().double()
    control=baseline()
    errors=[]
    for i,(h,w) in enumerate(((55,61),(64,80),(112,109),(159,97))):
        x=torch.rand(1,3,h,w,dtype=torch.float64,generator=torch.Generator().manual_seed(5219+i))
        diff=(orig(x)-control(x)).abs()
        errors.append(dict(h=h,w=w,max_abs=diff.max().item(),mean_abs=diff.mean().item()))
        print('FP64',errors[-1],flush=True)
        assert errors[-1]['max_abs']<1e-8
    control.float()
    assert all(torch.isfinite(p).all() for p in control.parameters())
    plan=json.loads((OUT/'selection.json').read_text(encoding='utf8'))
    assert digest(OUT/'compact_x4.pt')==plan['sha256']
    assert plan['selected']['params']==count(control)
    cfg=dict(official_sha=SHA,official_params=count(orig),control_sha=fingerprint(control),params=count(control),
             model_sha=plan['sha256'],method='full-rank 30-dim, EMA, algebra only, 1st column Q/V normalization',
             sizes=PATCHES,group=10,flank=32,projection=False,tf32=False,precision='fp32',fp64=errors)
    target=folder/'control.json'
    if target.exists():
        old=json.loads(target.read_text(encoding='utf8'))
        assert all(old[k]==cfg[k] for k in cfg if k!='fp64')
    atomic_json(target,cfg)
    print('Matched parameters',cfg['control_sha'],cfg['params'],flush=True)


def checked():
    setup()
    params=json.loads((FOLDER/'control.json').read_text(encoding='utf8'))
    assert params['official_sha']==SHA and params['model_sha']==digest(OUT/'compact_x4.pt')
    control=baseline().float()
    assert fingerprint(control)==params['control_sha']
    return params,control


@torch.inference_mode()
def measure():
    plan,control=checked()
    models={'control':control.cuda(),'deploy':load_deploy(OUT/'compact_x4.pt','cuda')}
    assert all(count(m)==plan['params'] for m in models.values())
    results=latency(models,[(180,320),(270,480),(360,640)],7)
    atomic_json(FOLDER/'speed.json',dict(plan=plan,device=torch.cuda.get_device_name(),rounds=7,network=results))


@torch.inference_mode()
def evaluate(split):
    plan,control=checked()
    control.cuda()
    valid=split=='valid'
    rows=read_csv(MAN/'valid_x4.csv') if valid else check_manifest()
    expected={'DIV2K':100} if valid else SIZE
    locked=OUT/('locked_'+split)
    prior=json.loads((locked/'verified.json').read_text(encoding='utf8'))
    assert prior['config']['model_sha']==plan['model_sha'] and prior['config']['reference_sha']==SHA
    assert prior['audit']['score_file_sha']==digest(locked/'per_image.csv')
    assert prior['config']['manifest']==digest(MAN/('valid_x4.csv' if valid else 'test.csv'))
    scores_by_id={(v['dataset'],v['id']):v for v in read_csv(locked/'per_image.csv')}
    assert len(scores_by_id)==len(rows)==sum(expected.values())
    data=[]
    with ThreadPoolExecutor(max_workers=3) as thread:
        queue=[]
        def collect():
            dataset,id_,future=queue.pop(0)
            p,s=future.result()
            r=scores_by_id[dataset,id_]
            cand,cssim=float(r['psnr']),float(r['ssim'])
            op,os=float(r['reference']),float(r['ssim_reference'])
            data.append(dict(dataset=dataset,id=id_,psnr=cand,ssim=cssim,reference=p,ssim_reference=s,
                             delta=cand-p,ds=cssim-s,official=op,official_ssim=os,control_drift=p-op))
        for row in rows:
            low,high=load_images(row)
            out=control(tensor(low)/255.)
            assert torch.isfinite(out).all() and out.shape==(1,3,*high.shape[:2])
            img=out.clamp(0,1).mul(255).round().byte()[0].permute(1,2,0).cpu().numpy()
            queue.append((row['dataset'],row['id'],thread.submit(scores,high,img,4)))
            if len(queue)>=3:collect()
            if len(data) and len(data)%50==0:print(split,len(data),flush=True)
        while queue:collect()
    assert len(set((x['dataset'],x['id']) for x in data))==len(rows)
    groups=[paired([x for x in data if x['dataset']==key],key) for key in expected]
    assert [q['n'] for q in groups]==list(expected.values())
    if not valid:groups.append(paired(data,'all'))
    drift=paired([dict(dataset=x['dataset'],psnr=x['reference'],ssim=x['ssim_reference'],
                       reference=x['official'],ssim_reference=x['official_ssim']) for x in data],split)
    file=FOLDER/(split+'_images.csv')
    write_rows(file,data)
    write_rows(FOLDER/(split+'_summary.csv'),groups)
    audit=dict(config=plan,split=split,source_sha=prior['audit']['score_file_sha'],csv_sha=digest(file),
               control_vs_official=drift,results=groups)
    # */valid.json is reserved for stepwise training/validation histories.
    atomic_json(FOLDER/(split+'_comparison.json'),audit)
    print(split,'delta',groups[-1]['delta'],'drift',drift['delta'],'CI',groups[-1]['lo'],groups[-1]['hi'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','valid','test','speed'])
    opt=parser.parse_args()
    if opt.mode=='verify':verify()
    elif opt.mode=='speed':measure()
    else:evaluate(opt.mode)
