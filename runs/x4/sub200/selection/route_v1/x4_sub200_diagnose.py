"""Confirm response residuals after calibrating each block locally on uncompressed inputs."""
from x4_sub200_fit import *
def run():
    setup()
    torch.set_num_threads(3)
    pre='cpu'
    x=torch.randn(16,3,64,64)
    raw=np.load(Path('runs/x4/compact/div96/pack.npy'),mmap_mode='c')
    x=torch.tensor(raw[::100,16:80,16:80,:3]).permute(0,3,1,2).float().div_(255).contiguous().to(pre)
    full=teacher(pre).core
    reduced=build(settings()).to(pre).requires_grad_(False)
    z=apply(full.to_feat,x)
    for i,(old,mod) in enumerate(zip(full.feats,reduced.core.feats)):
        true=apply(old,z)
        goal=true-z
        acts,errs=match(old,mod,z[:24],goal[:24])
        e=approximate(acts,goal[:24],mod.mid_conv,old.mid_conv,.001)
        test=apply(mod,z)
        diff=test-true
        restored=apply(mod.mid_conv,acts)
        print('Block',i,'std x/y/goal',float(z.std()),float(true.std()),float(goal.std()))
        print('fit/e/actual err/fwd diff/check/reference',e,float((restored-goal[:24]).std()/goal[:24].std()),
          float((restored+z[:24]-test[:24]).abs().max()),float(diff[24:].std()/goal[24:].std()),float(diff.std()/true.std()))
        z=true
if __name__=='__main__':
    from pathlib import Path
    run()
