"""A vs D, CUDA FP32. Only updates scratch models in memory, no checkpoint writes."""
import copy, time
from train_x4_jepa import (OUT, BATCH, SEED, EMA, LR, HEAD_LR, AUX, ContextPredictor,
                          cust_windows, network, masks, masked, encode, pooled, discrepancy)
from train_x4 import get_pair, get_rows, torch, cv2, F, np, atomic_json, now, digest
from x4_cust_dino import tensor

N,WARM=32,6
ARMS='AD'
def report(values):
    data={k:{key:round(float(v),4) for key,v in zip(('p25','median','p75'),np.percentile(a,[25,50,75]))}
          for k,a in values.items()}
    data['median_D_div_A']=round(data['D']['median']/data['A']['median'],5)
    data['ms_all']=values
    return data

def bench(fn):
    times={k:[] for k in ARMS}
    for i in range(N+WARM):
        for k in (ARMS if i%2==0 else ARMS[::-1]):
            torch.cuda.synchronize()
            t=time.perf_counter_ns()
            v=fn(k,i)
            torch.cuda.synchronize()
            dt=(time.perf_counter_ns()-t)/1e6
            if i>=WARM:times[k].append(dt)
            assert torch.isfinite(v).all()
    result=report(times)
    print({k:v for k,v in result.items() if k!='ms_all'},flush=True)
    return result

def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(SEED)
    cust_windows.install()
    train,valid=get_rows(False)
    paths=[OUT/f'{k}_000500.pt' for k in ARMS]+[OUT/'last.pt']
    hashes=[digest(p) for p in paths]
    metadata=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),seed=SEED,
                  precision='FP32, TF32 off',measured=N,warmup=WARM,unit='ms',
                  timing='alternating AD/DA, CUDA synchronized wall time, GPU-resident data; no IO',
                  train_input=[BATCH,3,64,64],inference_input=[1,3,256,256],scale=4,started=now())
    # Original LR and HR RGB crops, no data loading in the timed sections.
    views=[]
    for item in valid[:8]:
        a,_=get_pair(item,False)
        assert min(a.shape[:2])>=256
        h,w=[(n-256)//2 for n in a.shape[:2]]
        views.append(tensor(a[h:h+256,w:w+256])/255.)
    nets={k:network() for k in ARMS}
    for k,p in zip(ARMS,paths):
        nets[k].load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['params'])
    print('Inference latency per image',flush=True)
    with torch.inference_mode():
        metadata['inference']=bench(lambda k,i:nets[k](views[i%len(views)]))
    del views,nets
    lr,hr=[],[]
    for item in train[:16]:
        x,y=get_pair(item,False)
        a,b=[(n-64)//2 for n in x.shape[:2]]
        lr.append(tensor(x[a:a+64,b:b+64])/255.)
        hr.append(tensor(y[4*a:4*a+256,4*b:4*b+256])/255.)
    batches=[(torch.cat(lr[j:j+BATCH]),torch.cat(hr[j:j+BATCH])) for j in range(0,len(lr),BATCH)]
    nets={k:network().requires_grad_(True).train() for k in ARMS}
    teacher=copy.deepcopy(nets['D']).requires_grad_(False).eval()
    head=ContextPredictor().cuda()
    mg=torch.Generator(device='cuda').manual_seed(SEED+1)
    opts={k:torch.optim.Adam([dict(params=n.parameters(),lr=LR)]+
            ([dict(params=head.parameters(),lr=HEAD_LR)] if k=='D' else []),fused=True)
          for k,n in nets.items()}
    def step(k,i):
        x,y=batches[i%len(batches)]
        net=nets[k]
        opt=opts[k]
        if k=='D':
            m=masks(BATCH,mg)
            hidden=masked(x,m)
            with torch.no_grad():
                target=F.layer_norm(pooled(encode(teacher,x)),(30,))
        opt.zero_grad(set_to_none=True)
        loss=F.l1_loss(net(x),y)
        if k=='D':
            loss=loss+AUX*discrepancy(head(encode(net,hidden),m),target,m)
        loss.backward()
        opt.step()
        if k=='D':
            with torch.no_grad():
                torch._foreach_lerp_(list(teacher.parameters()),list(net.parameters()),1-EMA)
        return loss.detach()
    print('Training latency per update, isolated in-memory copies',flush=True)
    metadata['training']=bench(step)
    assert hashes==[digest(p) for p in paths]
    metadata['finished']=now()
    metadata['checkpoints_unchanged']=True
    metadata['timed_passes']='A: SR+L1+backward+Adam; D: A plus mask, masked encoder, EMA encoder, predictor, auxiliary backward, EMA update'
    atomic_json(OUT/'analysis'/'speed.json',metadata)
if __name__=='__main__':main()
