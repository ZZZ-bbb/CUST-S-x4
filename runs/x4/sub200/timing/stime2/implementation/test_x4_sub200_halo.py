"""Exact eager CUST mask, backward and regrouping tests for mixed halos."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from x4_sub200_hybrid import load
from x4_sub200_windows import retarget
from x4_sub200 import ROOT,check,setup,export
from x4_sub200_cost import count_ops
from test_x4_sub200_routes import reference
import torch,tempfile
from pathlib import Path


def run():
    setup()
    torch.set_num_threads(2)
    torch.manual_seed(656974)
    net=load(ROOT/'r3/ema_050000.pt')
    for steps in ['12345678','7','157','26']:
     hs=[16*int(str(k) in steps) for k in range(1,9)]
     model=retarget(net,None,halos=hs)
     assert check(model)==198873
     assert hs==[k.cust.attn.flank for k in model.core.feats]
     a=count_ops(model,180,320)['mac']
     b=count_ops(net,180,320)['mac']
     assert a-b==len(steps)*32*59*192*320
     with torch.no_grad():
      for s in [(1,3,65,81),(1,3,43,53),(2,3,47,53)]:
       x=torch.rand(s)
       actual=model(x)
       truth=reference(model,x)
       torch.testing.assert_close(actual,truth,atol=1.e-6,rtol=1.e-6)
       model(x.flip(-1))
       assert torch.equal(model(x),actual)
     with tempfile.TemporaryDirectory() as tmp:
      key=Path(tmp)/'dump.pt'
      export(model,key)
      replay=load(key)
      assert replay.spec==model.spec
      with torch.no_grad():assert torch.equal(replay(x),actual)
     model.train().requires_grad_(True)
     im=torch.rand(2,3,42,57)
     out=model(im)
     out.square().mean().backward()
     g=[p.grad.clone() for p in model.parameters()]
     model.zero_grad(set_to_none=True)
     r=reference(model,im)
     r.square().mean().backward()
     torch.testing.assert_close(out,r,atol=1.e-6,rtol=1.e-6)
     for v,p in zip(g,model.parameters()):torch.testing.assert_close(v,p.grad,atol=1.e-6,rtol=1.e-4)
     print(steps,check(model),'gradients, input order, reference, parameter counts and MACs agree',flush=True)

if __name__=='__main__':run()
