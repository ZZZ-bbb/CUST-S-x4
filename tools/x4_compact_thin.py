"""Produce a trainable thin-attention initializer from training-only calibration."""
import argparse
import torch
from x4_compact import OUT,count,setup,PATCHES
from x4_compact_fast import save_deploy,load_deploy
from x4_compact_spectrum import read,compress,size
from x4_compact_rankprobe import candidate_ranks,ops
from train_x4 import digest


@torch.no_grad()
def convert(a):
    setup()
    m,stats,meta=read(a.calibration)
    ranks=candidate_ranks()[a.scheme]
    sizes=meta['sizes']
    dst=OUT/a.output
    assert size(ranks)<300000 and not dst.exists()
    m=compress(m,stats,ranks).eval()
    offsets=[s-t for s,t in zip(sizes,PATCHES)]
    info=dict(source=meta['args']['weight'],source_sha256=meta['sha'],stats=meta['stats_sha'],
              calibration=a.calibration,scheme=a.scheme)
    save_deploy(m,dst,offset=offsets[0] if len(set(offsets))==1 else 0,sizes=sizes,extra=info)
    loaded=load_deploy(dst)
    assert count(m)==count(loaded)==size(ranks)
    assert sum(t.numel() for t in loaded.state_dict().values())==count(loaded)
    for h,w in [(74,94),(80,80)]:
        x=torch.rand(1,3,h,w)
        assert torch.equal(m(x),loaded(x))
    print('Verified',dst,count(loaded),digest(dst))
    print('Estimated FLOP change in GFLOPs vs original CUST',ops(sizes,ranks))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    p.add_argument('--calibration',default='spec01')
    p.add_argument('--scheme',choices=list(candidate_ranks()),default='r16')
    convert(p.parse_args())
