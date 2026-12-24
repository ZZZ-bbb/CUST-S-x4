"""One-batch integration test of masked, cross-resolution feature prediction.
No validation/test inputs and no optimizer update or model writes.
"""
from x4_cust_dino import network, predict, setup_cuda, tensor, ROOT, MODEL, SHA
from x4_v3_routes import load_model, HASH
from train_x4 import MAN, read_csv, get_pair, require, digest, atomic_json
import torch
from torch import nn
from torch.nn import functional as F

OUT = ROOT.parent/"runs"/"x4"/"analysis"/"jepa_probe"

@torch.no_grad()
def targets(teacher, hr):
    # Mid-level patch tokens, before the final norm. Skip class/register tokens.
    taps=[]
    hook=teacher.blocks[5].register_forward_hook(lambda m,x,out:taps.append(out))
    try:
        mu=hr.new_tensor([.485,.456,.406])[None,:,None,None]
        sd=hr.new_tensor([.229,.224,.225])[None,:,None,None]
        teacher.forward_features((hr-mu)/sd)
    finally:
        hook.remove()
    z=taps[0][:,teacher.num_prefix_tokens:]
    require(z.shape==(len(hr),256,384),"teacher spatial grid")
    return F.layer_norm(z,(384,)).transpose(1,2).reshape(len(hr),384,16,16)

def main():
    setup_cuda()
    torch.manual_seed(2304)
    rows=read_csv(MAN/"train_x4.csv")[:4]
    require([r["id"] for r in rows]==["0001","0002","0003","0004"],"train only")
    lows,highs=[],[]
    for r in rows:
        a,b=get_pair(r,False)
        i,j=[(n-64)//2 for n in a.shape[:2]]
        lows.append(tensor(a[i:i+64,j:j+64])/255.)
        highs.append(tensor(b[i*4:i*4+256,j*4:j*4+256])/255.)
    x,y=torch.cat(lows),torch.cat(highs)
    teacher=load_model("cuda").requires_grad_(False)
    student=network().requires_grad_(True)
    head=nn.Sequential(nn.AvgPool2d(4),nn.Conv2d(30,96,3,padding=1),nn.GELU(),
                       nn.Conv2d(96,384,3,padding=1)).cuda()
    # Mask the auxiliary LR view BEFORE encoding; the RGB path uses clean LR.
    mask=torch.zeros(len(x),1,16,16,device="cuda",dtype=torch.bool)
    for n,(i,j) in enumerate([(2,2),(6,6),(2,6),(6,2)]):
        mask[n,:,i:i+8,j:j+8]=True
    hidden=mask.repeat_interleave(4,2).repeat_interleave(4,3)
    masked_lr=x.masked_fill(hidden,.5)
    high_z=targets(teacher,y)
    sr=student(x)
    _,feat=predict(student,masked_lr)
    pred_z=head(feat)
    require(pred_z.shape==high_z.shape and not high_z.requires_grad,"feature target")
    latent=(1-F.cosine_similarity(pred_z,high_z,dim=1))[mask[:,0]].mean()
    rgb=F.l1_loss(sr,y)
    w=student.to_feat.weight
    g1=torch.autograd.grad(rgb,w,retain_graph=True)[0]
    g2=torch.autograd.grad(latent,w,retain_graph=True)[0]
    lam=.005
    (rgb+lam*latent).backward()
    norms=[g1.norm().item(),g2.norm().item(),w.grad.norm().item(),head[-1].weight.grad.norm().item()]
    require(all(0<a<float("inf") for a in norms),"missing gradients")
    require(torch.allclose(w.grad,g1+lam*g2,rtol=1e-4,atol=1e-7),"joint gradient")
    require(all(p.grad is None for p in teacher.parameters()),"teacher received gradients")
    aux_params=sum(p.numel() for p in head.parameters())
    del head,teacher
    with torch.no_grad():
        rgb_only=student(x)
        diff=(sr-rgb_only).abs().max().item()
    require(diff<1e-6 and digest(MODEL)==SHA,"standalone / original weights")
    result=dict(check="one_batch_gradient_only",optimizer_steps=0,ids=[r["id"] for r in rows],
        crop="center",seed=2304,lr=list(x.shape),hr=list(y.shape),tokens=list(high_z.shape),
        masked_tokens=int(mask.sum()),total_tokens=mask.numel(),teacher="DINOv3-S/16 block 6",
        teacher_sha=HASH,base_sha=SHA,params_inference=sum(p.numel() for p in student.parameters()),
        train_only_head=aux_params,teacher_frozen=True,lambda_probe=lam,l1=rgb.item(),
        cosine_loss=latent.item(),first_conv_grad_rgb=norms[0],first_conv_grad_aux=norms[1],
        first_conv_grad_combined=norms[2],head_grad=norms[3],weighted_aux_rgb_ratio=lam*norms[1]/norms[0],
        sr_max_abs_diff_after_removal=diff)
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/"check.json",result)
    print(result)

if __name__=="__main__":
    main()
