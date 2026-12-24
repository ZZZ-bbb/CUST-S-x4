"""Change only the support of existing attention layers without fitting weights."""
import argparse,copy
import torch
from x4_sub200 import ROOT,setup,check,export
from x4_sub200_hybrid import build,load
from x4_four_eval import tr,stamp

def retarget(net,side,overlap=None,flank=None,partition=None,transient=None,routes=None,halos=None):
    spec=copy.deepcopy(net.spec)
    n=len(spec['layers'])
    def expand(raw):
        return [raw[j%len(raw)] for j in range(n)]
    if side:
        assert all(8<=p<=32 for p in side)
        spec['windows']=expand(side)
    if overlap:
        assert all(u in (0,1,2) for u in overlap)
        spec['overlap']=expand(overlap)
    if flank is not None:
        assert flank in (0,8,16)
        spec['flank']=flank
    if partition:
        spec.setdefault('branches',['AA']*n)
        spec['partition']=expand(partition)
    if transient is not None:
        spec.setdefault('branches',['AA']*n)
        spec['transient']=bool(transient)
    if routes is not None:
        spec.setdefault('branches',['AA']*n)
        spec['routes']=list(map(int,routes))
    if halos is not None:
        assert len(halos)==n and 'routes' in spec
        spec['halos']=list(halos)
    after=build(spec)
    after.load_state_dict(net.state_dict(),strict=True)
    assert check(after)==check(net)<200000
    assert all(torch.equal(net.state_dict()[k],v) for k,v in after.state_dict().items())
    return after

def publish(name,key,side,overlap=None,flank=None,partition=None,transient=None,routes=None,halos=None,*,run_dir=None):
    assert name.isidentifier()
    path=ROOT/key
    assert path.resolve().is_relative_to(ROOT.resolve()) and path.is_file()
    original=load(path)
    net=retarget(original,side,overlap,flank,partition,transient,routes,halos)
    folder=ROOT/name if run_dir is None else run_dir
    assert folder.resolve().is_relative_to(ROOT.resolve())
    folder.mkdir(exist_ok=False)
    config=dict(operation='geometry',init=key,source=tr.digest(path),parameters=check(net),spec=net.spec,before=original.spec)
    tr.atomic_json(folder/'config.json',config)
    dest=folder/'initial.pt'
    export(net,dest,source=config['source'],calibration=tr.digest(folder/'config.json'))
    replay=load(dest)
    assert replay.spec==net.spec
    assert all(torch.equal(original.state_dict()[k],v) for k,v in replay.state_dict().items())
    rec=dict(sha=tr.digest(dest),parameters=check(replay),source=config['source'],same_weights=True)
    tr.atomic_json(folder/'check.json',rec)
    print(stamp(),name,check(net),net.spec['windows'],net.spec.get('overlap'),net.spec['flank'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--side',nargs='+',type=int)
    p.add_argument('--overlap',nargs='+',type=int)
    p.add_argument('--flank',type=int)
    p.add_argument('--partition',nargs='+')
    p.add_argument('--transient',action='store_true',default=None)
    p.add_argument('--routes',type=str,help='One source layer number per block, starting at 1. Use 0 for a missing cluster.')
    p.add_argument('--halos',type=int,nargs='+',choices=(0,16),help='Extra sorted keys per side at each layer')
    a=p.parse_args()
    setup()
    publish(a.name,a.model,a.side,a.overlap,a.flank,a.partition,a.transient,a.routes,a.halos)
