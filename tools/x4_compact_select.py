"""Lock one validation-selected model. This program does not read benchmark scores."""
import argparse
import json
from types import SimpleNamespace
import numpy as np
import torch
from train_x4 import digest,read_csv,write_rows,atomic_json,get_rows
from x4_compact import OUT
from x4_compact_fast import load_deploy
from x4_compact_freeze import main as freeze
from x4_compact_candidates import model
from x4_compact_probe import projection
from x4_compact_affine import affine


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


@torch.no_grad()
def main(a):
    folder=OUT/a.run
    config=read(folder/'config.json')
    assert config['args']['split']=='all' and config['args']['method']=='stream' and config['args']['reduction']=='all'
    assert config['ids']==[r['id'] for r in get_rows(False)[1]]
    assert not (OUT/a.output).exists()
    rows=read_csv(folder/'scores.csv')
    assert [r['id'] for r in rows]==config['ids'] and len(rows)==100
    trials=[]
    for key,m in config['models'].items():
        assert m['sha']==digest(OUT/m['file']) and m['count']<300000
        assert m['ranks']==[[24,24]]*8
        for project in [False,True]:
            tag=key+('_bounded' if project else '')
            diffs=np.array([[float(row[tag+'_p'])-float(row['reference']),float(row[tag+'_s'])-float(row['reference_ssim'])] for row in rows])
            assert np.isfinite(diffs).all()
            costs=m['cost']
            trials.append(dict(key=key,tag=tag,correction=project,params=m['count'],
                               val_delta=float(diffs[:,0].mean()),ssim_delta=float(diffs[:,1].mean()),wins=int((diffs[:,0]>0).sum()),
                               mean_extra_gflops=float(np.mean(list(costs.values()))),**costs))
    best=max(x['val_delta'] for x in trials)
    # Engineering tradeoff declared before opening the held-out split.
    passing=[x for x in trials if x['val_delta']>=best-a.margin and x['ssim_delta']>=0]
    selected=min(passing,key=lambda x:(x['mean_extra_gflops'],-x['val_delta']))
    m=config['models'][selected['key']]
    src=OUT/m['file']
    cp=torch.load(src,map_location='cpu',weights_only=True)
    scale=(1+m['offset']*.01)/(1+cp['offset']*.01)
    params=dict(source=m['file'],offset=m['offset'],group=m['group'],flank=m['flank'],sizes=None,cust=1.,
                meda=1.,match_temp=False,relative_temp=scale,project=selected['correction'],reuse='stream',reduction='all',output=a.output)
    freeze(SimpleNamespace(**params))
    net=load_deploy(OUT/a.output)
    expected=model(m['file'],m['offset'],'stream')
    affine(expected,'all')
    for b in expected.feats:
        b.cust.attn.group_size=m['group']
        b.cust.attn.flank=m['flank']
    for h,w in [(64,64),(71,97),(127,126)]:
        x=torch.rand(1,3,h,w)
        y=expected(x)
        if selected['correction']:y=projection(y,x,.5)
        assert torch.equal(net(x),y)
    write_rows(folder/'selection.csv',trials)
    atomic_json(OUT/'selection.json',dict(validation_run=a.run,margin_db=a.margin,max_val_delta=best,
            rule='Within the specified PSNR margin and nonnegative SSIM delta, minimum mean excess GEMM+conv GFLOPs over the five calibration shapes, then higher PSNR.',
            selected=selected,configuration=params,sha256=digest(OUT/a.output),validation_sha=digest(folder/'scores.csv'),
            input_config_sha=digest(folder/'config.json'),training_sha=digest(src)))
    print('Selected',selected,params,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='choose01')
    p.add_argument('--output',default='compact_x4.pt')
    p.add_argument('--margin',type=float,default=.002)
    main(p.parse_args())
