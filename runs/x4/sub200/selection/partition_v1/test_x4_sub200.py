"""CPU regression checks for overlap, geometry, offline loss and dense counts."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import unittest
import torch
import numpy as np
from x4_sub200 import ROOT,check,load,setup,settings,build
from cust_windows import axis,divide,reverse
from x4_sub200_fast import geometry
from x4_sub200_teacher import maps,luminance
from train_x4_sub200 import Reconstruction,augment,tr

def initialize_fixture(net):
    # Production loading replaces PositionAndFeatures.weight with learned
    # values. Explicitly initialize that empty placeholder for random tests.
    from x4_compact_affine import PositionAndFeatures
    for layer in net.modules():
        if isinstance(layer,PositionAndFeatures):
            torch.nn.init.xavier_uniform_(layer.weight)
    return net

class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        spec=settings(7,68,48)
        spec.update(middle='center',windows=[16,15,16,16,15,16,16],overlap=[1,0,0,1,1,0,1],no_lth=[4,6,7])
        cls.m=initialize_fixture(build(spec))
    def test_dense_count(self):
        self.assertLess(check(self.m),200000)
        self.assertFalse(list(self.m.buffers()))
        self.assertEqual(check(self.m),sum(t.numel() for t in self.m.parameters()))
    def test_axis(self):
        for p in [10,12,14,15,16,18,19,20,21,22,23,24,25,26]:
            for step in (p,p-1):
                for h in range(33,553):
                    positions,gain=axis(h,step,p)
                    weights=np.bincount(positions.reshape(-1),minlength=h)*gain
                    self.assertEqual(len(weights),h)
                    self.assertTrue(np.all(weights==1.))
    def test_reassemble(self):
        for h,w,p in [(33,62,15),(41,65,16),(71,83,20),(64,64,16),(70,81,18)]:
            for overlap in (0,1,2):
                src,take,f=geometry(h,w,p,torch.device('cpu'),overlap)
                arr=torch.arange(h*w)
                valid=take>=0
                back=src[take[valid].long()]
                self.assertTrue(torch.equal(back,arr[:,None].expand_as(take)[valid]))
                if overlap<2:self.assertTrue(torch.all(valid.sum(1)*f==1))
    @torch.inference_mode()
    def test_meda(self):
        # A separate per-patch implementation with no reuse of gathered projections.
        for batch,h,w,idx in [(1,49,57,0),(2,57,61,1),(2,64,64,6),(1,65,69,4)]:
            block=self.m.core.feats[idx]
            p=block.patch_size
            m=block.meda
            step=p-m.overlap
            x=torch.randn(batch,30,h,w)
            actual=m(x,p)
            z=m.lth(x)
            patches,_,_=divide(z,step,p)
            a=patches.reshape(-1,30,p*p).transpose(1,2)
            s=m.attn(m.norm1(a))+a
            back=reverse(s.transpose(1,2).reshape_as(patches),z,step,p)
            back=back.flatten(2).transpose(1,2)
            goal=(back+m.ffn(m.norm2(back),(h,w))).transpose(1,2).reshape_as(x)
            torch.testing.assert_close(actual,goal,rtol=2e-5,atol=3e-6)
    @torch.inference_mode()
    def test_support_only(self):
        from x4_sub200_windows import retarget
        m=retarget(self.m,[16,21,24],[1,0],0)
        self.assertEqual(check(self.m),check(m))
        self.assertEqual(m.spec['windows'],[16,21,24,16,21,24,16])
        self.assertFalse(m.spec==self.m.spec)
        x=torch.randn(1,30,76,87)
        for b in m.core.feats[1:3]:
            p=b.patch_size
            v=b.meda
            actual=v(x,p)
            step=p-v.overlap
            z=v.lth(x)
            patches,_,_=divide(z,step,p)
            t=patches.reshape(-1,30,p*p).transpose(1,2)
            res=v.attn(v.norm1(t))+t
            joined=reverse(res.transpose(1,2).reshape_as(patches),z,step,p)
            joined=joined.flatten(2).transpose(1,2)
            goal=(joined+v.ffn(v.norm2(joined),x.shape[-2:])).transpose(1,2).reshape_as(x)
            torch.testing.assert_close(actual,goal,rtol=2e-5,atol=3e-6)
    def test_full_frame_targets(self):
        item=tr.get_rows(False)[0][0]
        low,high=tr.get_pair(item,False)
        y=luminance(torch.from_numpy(high.copy()).permute(2,0,1)[None].float()/255.)
        e0,e1=maps(low,high,y)
        self.assertEqual(e0.shape,(low.shape[0]+1,low.shape[1]+1))
        self.assertLess(e1[-1,-1],e0[-1,-1]*.01)
        for k in range(8):
            t=torch.from_numpy(high[:256,:256].copy()).permute(2,0,1)[None].float()/255.
            expected=augment(torch.from_numpy(y[:256,:256])[None,None],k)
            real=luminance(augment(t,k))
            self.assertLessEqual(np.max(np.abs(real.astype(float)-expected[0,0].numpy())),1)
    def test_focus_tables(self):
        from x4_sub200_focus import errors,integral,lookup,priority
        rng=np.random.default_rng(47718)
        pair=[rng.integers(0,256,(353,439),dtype=np.uint8) for _ in range(3)]
        table=integral(errors(*pair))
        self.assertEqual(table.shape,(12,14,3))
        for p in (64,80):
            for i,j in ((0,0),(8,16),(88-p,104-p)):
                a,b,c=[t[i*4:i*4+p*4,j*4:j*4+p*4].astype(np.float64) for t in pair]
                y=lookup(table,i,j,p)
                np.testing.assert_array_equal(y,[np.mean((a-b)**2),np.mean((c-b)**2),np.mean((a-c)**2)])
                self.assertTrue(np.isfinite(priority(y)))
        self.assertGreater(priority([32.,9.,24.]),priority([9.,32.,24.]))
        self.assertEqual(priority([0.,0.,0.]),0.)
    def test_offline_gradient(self):
        net=self.m
        engine=Reconstruction(net,.5,.0025,False,offline=True)
        self.assertIsNone(engine.teacher)
        x=torch.rand(2,3,51,55)
        y=torch.rand(2,3,204,220)
        target=torch.rand(2,1,204,220)
        net.train()
        values=engine.loss(x,y,target,torch.tensor([.4,0.,0.]))
        self.assertTrue(torch.isfinite(values).all())
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
        self.assertAlmostEqual(float(values[3]),float(values[0]+.4*values[2]),places=6)
        net.eval()
        net.zero_grad(set_to_none=True)
    def test_asymmetric(self):
        import tempfile
        from pathlib import Path
        from x4_sub200 import export
        from x4_sub200_hybrid import build as branch_build,load as branch_load,Pass
        from x4_sub200_cost import count_ops
        spec=settings(6,30,48)
        spec.update(windows=[16]*6,overlap=[1,0]*3,flank=0,
            branches=['AA','AX','XA','XX','AF','FA'],no_lth=[3,5])
        net=initialize_fixture(branch_build(spec))
        self.assertLess(check(net),200000)
        self.assertTrue(isinstance(net.core.feats[3].cust,Pass))
        self.assertTrue(isinstance(net.core.feats[3].meda,Pass))
        data=torch.rand(2,3,44,49)
        y=net(data)
        self.assertEqual(y.shape,(2,3,176,196))
        y.square().mean().backward()
        self.assertTrue(all(v.grad is not None and v.grad.isfinite().all() for v in net.parameters()))
        using_all=build({k:v for k,v in spec.items() if k!='branches'})
        costs=count_ops(net,180,320)
        full=count_ops(using_all,180,320)
        self.assertLess(costs['mac'],full['mac'])
        self.assertEqual(costs['mid'],full['mid'])
        self.assertEqual(costs['cluster_ffn']*3,full['cluster_ffn']*2)
        self.assertEqual(costs['window_ffn']*3,full['window_ffn']*2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt'
            export(net,path)
            loaded=branch_load(path)
            self.assertTrue(torch.equal(loaded(data),y))
            self.assertEqual(check(loaded),check(net))
    def test_existing(self):
        for key in ('cal7c','cal7d','cal7e','cal7f','cal7g','cal6b','cal8c'):
            path=ROOT/key/'initial.pt'
            if path.is_file():self.assertLess(check(load(path)),200000)

if __name__=='__main__':unittest.main()
