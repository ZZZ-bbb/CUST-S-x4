"""CPU checks for compact x4 reparameterization. Does not read the benchmark split."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from x4_compact import base_net,compact,count,from_ema,setup
from x4_compact_fast import DEPLOY_SIZE,deploy,load_deploy,save_deploy
from x4_compact_probe import apply,fold,projection


class Equivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        cls.ref=from_ema().double()
        cls.product=compact(copy.deepcopy(cls.ref))
        cls.fast=deploy(copy.deepcopy(cls.product))

    def test_counts(self):
        self.assertEqual(count(self.ref),309213)
        self.assertEqual(count(self.product),309213-8*930-16*120)
        self.assertEqual(count(self.fast),298893)
        self.assertEqual(sum(x.numel() for x in self.fast.state_dict().values()),DEPLOY_SIZE)
        self.assertEqual(len(list(self.fast.buffers())),0)

    @torch.no_grad()
    def test_local_identities(self):
        x=torch.randn(2,11,30,dtype=torch.float64)
        y=torch.randn(2,15,30,dtype=torch.float64)
        for block,merged,out in zip(self.ref.feats,self.product.feats,self.fast.feats):
            a=block.cust.attn
            b=merged.cust.attn
            logits=(a.to_q(x)@a.to_k(y).transpose(-1,-2))*a.scale
            folded=(b.to_q(x)@y.transpose(-1,-2))*b.scale
            mask=torch.rand_like(logits)>.5
            mask[...,0]=True
            score=lambda z:z.masked_fill(~mask,-1e4).softmax(-1)
            torch.testing.assert_close(score(logits),score(folded),rtol=1e-11,atol=1e-12)
            for f,g in [(block.cust,out.cust),(block.meda,out.meda)]:
                u=torch.randn(2,30,6,5,dtype=torch.float64)
                a0=u.flatten(2).transpose(1,2)
                v=lambda branch:branch.norm2(u).flatten(2).transpose(1,2) if branch.norm2.channel_first else branch.norm2(a0)
                torch.testing.assert_close(f.ffn(v(f),(6,5)),g.ffn(v(g),(6,5)),rtol=1e-10,atol=1e-11)

    @torch.no_grad()
    def test_non_square(self):
        for h,w in [(45,57),(80,80),(87,123)]:
            x=torch.rand(1,3,h,w,dtype=torch.float64)
            torch.testing.assert_close(self.ref(x),self.fast(x),rtol=1e-9,atol=1e-9)

    @torch.no_grad()
    def test_fold_and_reload(self):
        z=copy.deepcopy(self.fast)
        z2=copy.deepcopy(self.fast)
        apply(z,8,1.08,1.1)
        fold(z2,8,1.08,1.1)
        x=torch.rand(1,3,57,78,dtype=torch.float64)
        torch.testing.assert_close(z(x),z2(x),rtol=1e-10,atol=1e-10)
        with TemporaryDirectory() as td:
            path=Path(td)/'example.pt'
            z2=z2.float()
            save_deploy(z2,path,offset=8,project=True)
            restored=load_deploy(path)
            pred=restored(x.float())
            target=projection(z2(x.float()),x.float(),.5)
            self.assertTrue(torch.equal(pred,target))
            self.assertEqual(pred.shape,(1,3,228,312))

    @torch.no_grad()
    def test_layer_windows(self):
        from x4_compact_freeze import configure
        from types import SimpleNamespace
        sizes=[12,14,16,18,12,14,24,18]
        a=SimpleNamespace(sizes=sizes,match_temp=True,offset=0,cust=1.10,meda=1.)
        left=configure(copy.deepcopy(self.fast),a,False)
        right=configure(copy.deepcopy(self.fast),a,True)
        x=torch.rand(1,3,68,79,dtype=torch.float64)
        torch.testing.assert_close(left(x),right(x),rtol=1e-10,atol=1e-10)
        with TemporaryDirectory() as td:
            path=Path(td)/'example.pt'
            save_deploy(right.float(),path,sizes=sizes)
            restored=load_deploy(path)
            self.assertEqual([b.patch_size for b in restored.feats],sizes)
            self.assertTrue(torch.equal(restored(x.float()),right(x.float())))

    def test_no_teacher(self):
        from x4_compact_cache import distill
        x=torch.rand(2,3,40,40,requires_grad=True)
        y=torch.rand_like(x)
        for kind in ['rgb','psnr','gated']:
            a=distill(x,y,None,0,.0025,kind)[0]
            b=distill(x,y,torch.full_like(y,float('nan')),0,.0025,kind)[0]
            self.assertTrue(torch.equal(a,b))
            self.assertTrue(torch.equal(torch.autograd.grad(a,x)[0],torch.autograd.grad(b,x)[0]))

    @torch.no_grad()
    def test_factor_projection(self):
        from x4_compact_spectrum import compress,capture
        z=copy.deepcopy(self.fast)
        stats=[]
        for b in z.feats:
            entry=dict.fromkeys(['n','query','key','gate','value','mean'],0)
            capture(entry,b.meda.attn,(torch.rand(3,144,30,dtype=torch.float64),))
            stats.append(entry)
        whole=compress(copy.deepcopy(z),stats,[[30,30]]*8)
        x=torch.rand(1,3,77,86,dtype=torch.float64)
        torch.testing.assert_close(z(x),whole(x),atol=1e-9,rtol=1e-9)
        projected=compress(copy.deepcopy(z),stats,[[16,16]]*8).float()
        self.assertEqual(count(projected),299853)
        with TemporaryDirectory() as td:
            path=Path(td)/'projected.pt'
            save_deploy(projected,path)
            restored=load_deploy(path)
            self.assertTrue(torch.equal(restored(x.float()),projected(x.float())))
            with self.assertRaises(AssertionError):
                save_deploy(whole,Path(td)/'oversized.pt')

    @torch.no_grad()
    def test_reduced_coordinates_and_overlap(self):
        from x4_compact_gauge import reduce_net
        from x4_compact_fast import attach_factors
        from x4_compact_affine import affine
        from x4_compact_share import sharing
        net=attach_factors(copy.deepcopy(self.fast),[[20,20]]*8).eval()
        z,_=reduce_net(copy.deepcopy(net))
        self.assertEqual(count(z),297293)
        folded=affine(copy.deepcopy(z),'all')
        self.assertEqual(count(folded),295053)
        self.assertEqual(sum(t.numel() for t in folded.state_dict().values()),295053)
        self.assertEqual(len(list(folded.buffers())),0)
        for h,w in [(62,83),(65,95)]:
            x=torch.rand(1,3,h,w,dtype=torch.float64)
            ref=net(x)
            for method in ['regular','reuse','stream']:
                torch.testing.assert_close(sharing(folded,method)(x),ref,atol=1e-9,rtol=1e-9)
        with TemporaryDirectory() as td:
            path=Path(td)/'basis.pt'
            save_deploy(folded.float(),path,reduction='all',reuse='stream')
            self.assertTrue(torch.equal(load_deploy(path)(x.float()),folded(x.float())))


if __name__=='__main__':unittest.main()
