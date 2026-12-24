"""Check the final replay, including D's context swap and hidden-pixel invariance."""
import train_x4_jepa as j
from train_x4_jepa import OUT, MODES, np, torch, F, require, read_csv, digest, MODEL, SHA, atomic_json
from train_x4 import get_pair,get_rows
from x4_cust_dino import tensor

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64'))]):
        last=torch.load(OUT/'last.pt',weights_only=True,map_location='cpu')
    require(last['step']==j.STEPS and digest(MODEL)==SHA,'weight or step mismatch')
    for k in MODES:
        s=torch.load(OUT/f'{k}_{j.STEPS:06d}.pt',weights_only=True,map_location='cpu')
        require(s['step']==j.STEPS and s['mode']==k,'export')
        require(all(torch.equal(t,last['net'][k][key]) for key,t in s['params'].items()),'export mismatch')
        require(all(v['step'].item()==j.STEPS for v in last['opt'][k]['state'].values()),'skipped step')
    net=j.network()
    net.load_state_dict(last['net']['D'])
    ema=j.network()
    ema.load_state_dict(last['ema'])
    require(any(not torch.equal(x,y) for x,y in zip(ema.feats.parameters(),net.feats.parameters())),'no momentum lag')
    pred=j.ContextPredictor().cuda().eval()
    pred.load_state_dict(last['head']['D'])
    crops=[]
    for row in get_rows(False)[1][:4]:
        lr,hr=get_pair(row,False)
        a,b=[(v-64)//2 for v in lr.shape[:2]]
        crops.append(tensor(lr[a:a+64,b:b+64])/255.)
    x=torch.cat(crops)
    m=torch.zeros(4,16,16,device='cuda',dtype=torch.bool)
    m[:,4:12,4:12]=True
    # Change only the hidden pixels; identical visible input must give identical predictions.
    alt=x.clone()
    alt[:,:,16:48,16:48]=1-x[:,:,16:48,16:48]
    p=pred(j.encode(net,j.masked(x,m)),m)
    q=pred(j.encode(net,j.masked(alt,m)),m)
    require(torch.equal(p,q) and not torch.equal(x,alt),'hidden-pixel leak')
    z=F.layer_norm(j.pooled(j.encode(ema,x)),(30,))
    z2=F.layer_norm(j.pooled(j.encode(ema,alt)),(30,))
    change=j.discrepancy(z,z2,m).item()
    require(change>0,'target should depend on hidden pixels')
    # Independently re-encode the swapped views using the original, unmodified CUST window code.
    swapped=pred(j.encode(net,j.masked(x.roll(1,0),m)),m)
    def dist(y):return (((1-F.cosine_similarity(y,z,dim=-1))*m.flatten(1)).sum(1)/64).cpu().numpy()
    rows=read_csv(OUT/f'context_{j.STEPS:06d}.csv')
    expected=np.array([[float(r[k]) for k in ('matched','swapped')] for r in rows])
    delta=float(np.max(abs(np.stack((dist(p),dist(swapped)),1)-expected[:4])))
    require(delta<1e-5,'context replay mismatch')
    # Resample four-image groups together because of the circular context swaps.
    gaps=(expected[:,1]-expected[:,0]).reshape(25,4).mean(1)
    idx=np.random.default_rng(2304).integers(0,25,(20000,25))
    lo,hi=np.quantile(gaps[idx].mean(1),[.025,.975])
    results=dict(optimizer_steps=j.STEPS,base_sha_unchanged=True,ema_lag=True,all_exports_match=True,
        hidden_pixel_max_prediction_difference=float((p-q).abs().max()),teacher_cosine_change=change,
        context_max_replay_error=delta,ids=[r["id"] for r in rows[:4]],swapped_minus_matched=gaps.mean(),
        n_blocks=25,group_bootstrap_95=[lo,hi],wins=int((expected[:,0]<expected[:,1]).sum()))
    atomic_json(OUT/'analysis'/'checks.json',results)
    print(results)
if __name__=='__main__':main()
