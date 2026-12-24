"""Frozen SST-XL+ x4 target encoder. No BasicSR training or online dependencies."""
from pathlib import Path
import sys,types,contextlib,time
import torch
import torch.nn.functional as F
import yaml
from train_x4 import ROOT,require,digest

SRC=ROOT/'models'/'sst_xl_plus_x4'
REV='bcd613284145ddc1cb19a85c781060c03c9aa4c3'
HF_REV='d52597f388fe9778dfa4252b683c2189dd5eea3d'
WEIGHTS=SRC/'SSTXLarge_Plus_DFLIP_X4.pth'
SHA='1caed4fd4dbbd75b61337fcfc507f93f0a3134183b692b341d3a21f5aec748e0'
CHECKS={'arch_utils.py':'3c8ce60d710566885b1d582dbf642ad646ac6bab31c61fa106e21187fe7f5c57',
        'sst_arch.py':'0fc4aeb11f7f84b73c7e1373cd88fe3f9957c49fd7e22e6142e16e31e1381b3b',
        'SSTXL_Plus_X4.yaml':'4160c6c0a609b28afcf3b7de82409c56b0d063c4deed2ed6bbccde4ff60d3eb9'}
DIM=224

def architecture():
    """Load only the two pinned author modules; skip BasicSR registry and use PyTorch's
    memory-efficient BF16 attention on Windows, retaining all RIB scaling and padding."""
    require(all(digest(SRC/f)==h for f,h in CHECKS.items()),'wrong SST source')
    libs=ROOT.parent/'.runtime'/'sst_deps'
    if str(libs) not in sys.path:sys.path.insert(0,str(libs))
    package='_frozen_sstxl'
    root=types.ModuleType(package)
    root.__path__=[]
    sys.modules[package]=root
    for name in ('arch_utils','sst_arch'):
        path=SRC/(name+'.py')
        code=path.read_text(encoding='utf8').split("if __name__ == '__main__':")[0]
        code=code.replace('from basicsr.utils.registry import ARCH_REGISTRY','').replace('@ARCH_REGISTRY.register()','')
        code=code.replace('warnings.simplefilter("default")','')
        if name=='arch_utils':
            code=code[:code.index('try:\n    from flash_attn_interface')]+'FLASH_ATTN_AVAILABLE = False\n\n'+code[code.index('def attention('):]
            code=code.replace('[SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION]','[SDPBackend.EFFICIENT_ATTENTION]')
        mod=types.ModuleType(package+'.'+name)
        mod.__file__=str(path)
        mod.__package__=package
        sys.modules[mod.__name__]=mod
        exec(compile(code,str(path),'exec'),mod.__dict__)
    return mod.SST

def load_teacher():
    require(digest(WEIGHTS)==SHA,'teacher checksum')
    cfg=yaml.safe_load((SRC/'SSTXL_Plus_X4.yaml').read_text(encoding='utf8'))
    kwargs=cfg['network_g'].copy()
    require(kwargs.pop('type')=='SST' and cfg['path']['param_key_g']=='params_ema','wrong teacher')
    require(kwargs['dim']==DIM and kwargs['upscaling_factor']==4 and kwargs['n_blocks']==10,'wrong SST dimensions')
    cls=architecture()
    with torch.random.fork_rng(devices=[]):
        model=cls(**kwargs)
    obj=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
    state=obj['params_ema']
    model.load_state_dict(state,strict=True)
    require(state.keys()==model.state_dict().keys() and all(torch.equal(state[k],v) for k,v in model.state_dict().items()),'teacher state')
    return model.requires_grad_(False).eval().cuda()

@torch.no_grad()
def feature(teacher,x):
    a=teacher.proj(x)
    return a+teacher.body(a)

def normalize(z):
    a=F.avg_pool2d(z,4,4).flatten(2).transpose(1,2)
    require(a.shape==(z.shape[0],256,DIM),'unexpected target shape')
    return F.layer_norm(a,(DIM,))

@torch.no_grad()
def target(teacher,x):
    return normalize(feature(teacher,x))

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    net=load_teacher()
    print('SST-XL+ EMA',sum(t.numel() for t in net.parameters()),flush=True)
    x=torch.rand(4,3,64,64,device='cuda')
    with torch.no_grad():
        for i in range(3):
            torch.cuda.synchronize()
            now=time.perf_counter()
            t=target(net,x)
            torch.cuda.synchronize()
            print(i,time.perf_counter()-now,t.shape,float(t.std()),torch.cuda.max_memory_allocated(),flush=True)
