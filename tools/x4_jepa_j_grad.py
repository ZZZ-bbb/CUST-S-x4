"""At fixed initial and final weights, measure how much the JEPA terms change SR gradients."""
import copy
import json
import math
from statistics import median
import train_x4_jepa_j as t
from train_x4_jepa_j import (torch, F, OUT, AUX, BATCH, SEED, tr, network, read_csv, write_rows,
                             require, atomic_json, encode, pooled, masked, discrepancy, frequency)
from x4_jepa_gh_grad import TrainReplay, BATCHES

AN=OUT/'analysis'


def measure(net,head,teacher,x,y,mrnd,k):
    # Flatten only shared SR parameters. Upsampling-only tensors have zero JEPA gradient.
    params=tuple(net.parameters())
    def grad(loss):
        values=torch.autograd.grad(loss,params,allow_unused=True)
        return torch.cat([(v if v is not None else torch.zeros_like(p)).flatten()
                          for p,v in zip(params,values)]).double()
    if k=='J':
        sr,m,_=t.guided_forward(net,x)
    else:
        sr,m=net(x),mrnd
    with torch.no_grad():
        target=F.layer_norm(pooled(encode(teacher,x)),(30,))
    pred=head(encode(net,masked(x,m)),m)
    aux=discrepancy(pred,target,m)
    primary=F.l1_loss(sr,y)+frequency(sr,y)
    p=grad(primary)
    a=grad(AUX*aux)
    total=p+a
    stats=dict(aux=aux.detach(),primary=primary.detach(),recon_norm=p.norm(),aux_norm=a.norm(),
               ratio=a.norm()/p.norm(),cos_aux=a.dot(p)/(a.norm()*p.norm()),
               cos_total=total.dot(p)/(total.norm()*p.norm()))
    return dict(zip(stats,torch.stack(list(stats.values())).tolist()))


def main():
    tr.BATCH=BATCH
    t.cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(SEED)
    t.cust_windows.install()
    config=json.loads((OUT/'config.json').read_text())
    require(t.digest(t.MAN/'train_x4.csv')==config['train_sha'] and AUX==config['aux_weight'],'config')
    state=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
    require(state['step']==t.STEPS,'need final checkpoint')
    data=TrainReplay(read_csv(t.MAN/'train_x4.csv'))
    net=network().requires_grad_(True).train()
    teacher=copy.deepcopy(net).requires_grad_(False).eval()
    head=t.init_head()
    batches=[]
    g=torch.Generator(device='cuda').manual_seed(SEED)
    mg=torch.Generator(device='cuda').manual_seed(SEED+1)
    for _ in range(BATCHES):
        x,y,_=data.sample(g)
        batches.append((x,y,t.masks(BATCH,mg)))
    require(torch.equal(g.get_state(),data.expected_state),'sampling')
    init=read_csv(OUT/'loss.csv')[0]
    rows=[]
    med={}
    for step in (0,t.STEPS):
        med[step]={}
        for k in 'RJ':
            if step:
                for key,obj in [('net',net),('ema',teacher),('head',head)]:
                    obj.load_state_dict(state[key][k])
            for i,(x,y,m) in enumerate(batches,1):
                r=measure(net,head,teacher,x,y,m,k)
                require(all(math.isfinite(v) for v in r.values()),'non-finite')
                if step==0 and i==1:
                    require(abs(r['aux']-float(init[k+'_aux']))<1e-5,'init JEPA')
                    require(abs(r['primary']-float(init[k])-float(init[k+'_fft']))<1e-6,'init SR')
                rows.append(dict(step=step,mode=k,batch=i,**r))
            med[step][k]={n:median(a[n] for a in rows[-BATCHES:]) for n in r}
            print(step,k,med[step][k],flush=True)
    AN.mkdir(parents=True,exist_ok=True)
    write_rows(AN/'grad.csv',rows)
    atomic_json(AN/'grad.json',dict(batches=BATCHES,crops=BATCHES*BATCH,seed=SEED,aux_weight=AUX,
                                    params=309213,optimizer_steps=0,median=med,checkpoint=t.digest(OUT/'last.pt')))


if __name__=='__main__':main()
