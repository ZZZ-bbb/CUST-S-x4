"""Re-time E/F in isolation. Use the same step implementation on scratch copies."""
import train_x4_jepa_ef as r
from x4_cust_dino import tensor
from x4_jepa_speed import N, WARM

def main():
    t=r.torch
    t.set_num_threads(2)
    r.cv2.setNumThreads(1)
    t.backends.cudnn.allow_tf32=False
    t.backends.cuda.matmul.allow_tf32=False
    t.manual_seed(r.SEED)
    r.cust_windows.install()
    paths=[r.OUT/'last.pt',r.MODEL]+[r.OUT/f'{k}_000500.pt' for k in r.MODES]
    before=[r.digest(p) for p in paths]
    inst=r.Trial()
    inst.g=t.Generator(device='cuda').manual_seed(r.SEED)
    inst.mg=t.Generator(device='cuda').manual_seed(r.SEED+1)
    x=[];y=[]
    for row in r.tr.get_rows(False)[0][:16]:
        a,b=r.tr.get_pair(row,False)
        i,j=[(n-64)//2 for n in a.shape[:2]]
        x.append(tensor(a[i:i+64,j:j+64])/255.)
        y.append(tensor(b[i*4:i*4+256,j*4:j*4+256])/255.)
    class Replay:
        batches=[(t.cat(x[n:n+4]),t.cat(y[n:n+4]),None) for n in range(0,16,4)]
        def sample(self,g):
            return self.batches[inst.step%4]
    inst.data=Replay()
    inst.net={'E':r.network().requires_grad_(True)}
    inst.net['F']=r.copy.deepcopy(inst.net['E'])
    inst.ema={k:r.copy.deepcopy(v).requires_grad_(False).eval() for k,v in inst.net.items()}
    inst.head={'E':r.init_head()}
    inst.head['F']=r.copy.deepcopy(inst.head['E'])
    inst.opt={k:t.optim.Adam([dict(params=inst.net[k].parameters(),lr=r.LR),
        dict(params=inst.head[k].parameters(),lr=r.HEAD_LR)],fused=True) for k in r.MODES}
    times={k:[] for k in r.MODES}
    for i in range(WARM+N):
        inst.step=i+1
        t.cuda.synchronize()
        vals,events=inst.one()
        t.cuda.synchronize()
        assert t.isfinite(vals).all()
        if i>=WARM:
            for k,(a,b) in events.items():times[k].append(a.elapsed_time(b))
    after=[r.digest(p) for p in paths]
    assert before==after
    med={k:float(r.np.median(v)) for k,v in times.items()}
    meta=dict(gpu=t.cuda.get_device_name(),n=N,warmup=WARM,batch=4,lr_size=64,precision='FP32',timing='per-arm CUDA events; data and common mask prepared separately',
              original_unchanged=True,median=med,ratio=med['F']/med['E'],milliseconds=times)
    print(med,meta['ratio'])
    r.atomic_json(r.OUT/'analysis'/'speed.json',meta)
if __name__=='__main__':main()
