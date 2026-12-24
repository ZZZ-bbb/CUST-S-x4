"""Synthetic shape, parameter and inference-cost screen for x4 SR designs. No training."""
import argparse
import collections
import copy
import json
import statistics
import sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).resolve().parent
X4 = HERE.parents[1]
SRC = X4 / "benchmark_x4" / "graphene"
sys.path.insert(0,str(SRC))
sys.path.insert(0,str(X4.parents[1]/"tools"))
from models import build
import cust_windows
from x4_cust_ref import CUSTNet

BASE = build.read_config(SRC / "configs/graphene-lightweight_x4.json")
PLANS = {
    # width, heads, stage depths, FFN hidden channels, residual conv, shared stages (zero based)
    "A": (60,6,[4,4],60,"1conv",[]),
    "B": (48,6,[2,4,4,2],48,"1conv",[]),
    "C": (48,6,[4,4,4,4],48,"3conv",[]),
    "D": (40,4,[6]*4,31,"1conv",[]),
    "E": (48,6,[6]*4,48,"1conv",[(0,2),(1,3)]),
}

def make_model(name):
    if name=="CUST-Small":
        model=CUSTNet(dim=30,upscaling_factor=4,patch_size=[12,14,16,18]*2,window_size=8,group_size=10)
        weights=torch.load(X4/"analysis"/"reference"/"cust_small_x4.pth",map_location="cpu",weights_only=True)
        model.load_state_dict(weights["params_ema"],strict=True)
        return model.eval()
    if name=="Graphene-light":
        return build.build_model(BASE,SRC/"graphene-lightweight_x4.pth").eval()
    dim,heads,depths,hidden,mode,share=PLANS[name]
    cfg=copy.deepcopy(BASE)
    assert dim%4==dim%heads==0 and int(dim*(hidden/dim))==hidden
    cfg["model"].update(embed_dim=dim,num_heads=[heads]*len(depths),depths=depths,
                        mlp_ratio=hidden/dim,resi_connection=mode,
                        ising_schedule=[[False]*(d-1)+[True] for d in depths])
    net=build.build_model(cfg).eval()
    for a,b in share:
        for x,y in zip(net.layers[a].residual_group.blocks,net.layers[b].residual_group.blocks,strict=True):
            y.attn=x.attn
            y.mlp=x.mlp
            assert y.norm1 is not x.norm1
    return net

def count(net):
    breakdown=collections.Counter()
    for k,v in net.named_parameters():
        group=k.split(".")[0]
        if group=="layers":
            group="stageconv" if "residual_group" not in k else k.split(".")[5]
        breakdown[group]+=v.numel()
    return dict(params=sum(breakdown.values()),groups=dict(breakdown))

@torch.no_grad()
def screen(models):
    x=torch.rand(1,3,64,64)
    result={}
    for name,model in models.items():
        row=count(model)
        with FlopCounterMode(display=False) as fc:
            y=model(x)
        assert y.shape==(1,3,256,256) and torch.isfinite(y).all()
        row["flops64"]={str(k):v for k,v in fc.get_flop_counts()["Global"].items()}
        row["gflops64"]=fc.get_total_flops()/1e9
        print(name,row["params"],row["gflops64"],flush=True)
        result[name]=row
    assert result["Graphene-light"]["params"]==691623 and result["CUST-Small"]["params"]==309213
    return result

@torch.inference_mode()
def latency(models,results):
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    cust_windows.install()
    names=list(models)
    for model in models.values():
        model.cuda()
    for h,w in [(64,64),(192,320)]:
        x=torch.rand(1,3,h,w,device="cuda")
        times={name:[] for name in names}
        for name,model in models.items():
            if name!="CUST-Small":
                build.prepare_masks(model,h,w)
            for _ in range(4):
                y=model(x)
            assert y.shape==(1,3,h*4,w*4) and torch.isfinite(y).all()
            del y
        torch.cuda.synchronize()
        for i in range(3):
            order=names[i*2:]+names[:i*2]
            for name in order:
                model=models[name]
                events=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
                model(x)
                events[0].record()
                for j in range(5):
                    model(x)
                    events[j+1].record()
                events[-1].synchronize()
                times[name].extend(a.elapsed_time(b) for a,b in zip(events,events[1:]))
        for name,series in times.items():
            key=f"ms_{h}x{w}"
            results[name][key]=statistics.median(series)
            results[name][key+"_raw"]=series
            print(key,name,round(statistics.median(series),3),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda",action="store_true",help="Time forward passes on random LR tensors")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(2304)
    models={name:make_model(name) for name in ["Graphene-light","CUST-Small",*PLANS]}
    result=dict(torch=str(torch.__version__),plans=PLANS,models=screen(models))
    if args.cuda:
        result["gpu"]=torch.cuda.get_device_name()
        latency(models,result["models"])
    filename="profile.json" if args.cuda else "cpu_counts.json"
    (HERE/filename).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")

if __name__=="__main__":
    main()
