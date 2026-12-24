"""Record the final choice before standard-set scoring. No test image access."""
import argparse,json
from pathlib import Path
import numpy as np
from x4_sub200 import ROOT,check,setup
from x4_sub200_hybrid import load
from x4_sub200_speed import sources,real_inputs
from x4_sub200_verify import verify
from x4_sub200_budget import validation
from x4_sub200_quality import groups
from x4_four_eval import tr,stamp,read,SHA

def summary(a):
    assert a.name.isidentifier() and a.valid.isidentifier() and a.timing.isidentifier()
    setup()
    v=verify(a.valid,'valid')
    timing=ROOT/'timing'/a.timing
    t=read(timing/'results.json')
    key=t['file']
    model=ROOT/key
    assert t['sha']==v['sha']==tr.digest(model) and key==v['path']
    assert t['parent']==v['parent']==SHA and t['torch']==v['torch'] and t['device']==v['device']
    assert v['mode']=='fast' and v['matched'] and v['timing']==a.timing
    assert v['timing_sha']==tr.digest(timing/'results.json')
    assert t['model_code']==sources(model)==v['model_code']
    assert t['csv_sha']==tr.digest(timing/'fps.csv')
    assert t['dtype']=='fp32' and not t['tf32'] and t['batch']==1
    assert t['rounds']==88 and t['real_frames']==[r['id'] for r in real_inputs(88)]
    assert t['validation']==v['manifest']==tr.digest(tr.MAN/'valid_x4.csv')
    net=load(model)
    assert check(net)==t['params']['fast']==t['params']['torch']==v['params']<200000
    assert t['params']['parent']==t['params']['parent_fast']==296013
    ids,top=groups()
    rows=tr.read_csv(ROOT/'valid'/a.valid/'per_image.csv')
    assert [r['id'] for r in rows]==ids and v['n']==len(ids)==100
    x=np.array([-float(r['delta']) for r in rows])
    assert abs(x.mean()-v['pooled']['loss'])<1.e-7
    same=np.array([-float(r['delta_matched']) for r in rows])
    assert abs(same.mean()-v['matched_pooled']['loss'])<1.e-7
    assert max(x.mean(),same.mean())<.15
    rec=dict(name=a.name,time=stamp(),path=key,sha=t['sha'],ref=SHA,parameters=v['params'],
        spec=net.spec,implementation=t['model_code'],timing=a.timing,timing_sha=v['timing_sha'],
        valid=a.valid,validation_sha=tr.digest(ROOT/'valid'/a.valid/'summary.json'),mean_db=float(x.mean()),
        top25_db=float(x[top[:25]].mean()),score=float(.65*x.mean()+.35*x[top[:25]].mean()),
        matched_mean_db=float(same.mean()),rounds=t['rounds'],speed={},purpose='Pre-test freeze from DIV2K only')
    for size,data in t['shapes'].items():
        assert size in ('720p','1080p')
        for row in data.values():
            assert len(row['observations'])==88
            assert abs(1000./np.median(row['observations'])-row['fps'])<1.e-8
        fast=data['fast']
        native=data['torch']
        assert abs((fast['fps']/data['parent_fast']['fps']-1)*100-fast['matched_gain'])<1.e-6
        assert min(fast['gain'],fast['matched_gain'])>=50.
        rec['speed'][size]=dict(fps=fast['fps'],gain=fast['matched_gain'],lo=fast['matched_lo'],
                                hi=fast['matched_hi'],native=native['gain'])
    assert len(rec['speed'])==2
    if a.probe:
        scores,meta=validation(a.probe)
        assert meta['device']=='cuda' and meta['fast'] and meta['hashes'][key]==t['sha']
        record=scores[key]
        assert abs(record['score']-rec['score'])<.00025
        rec['probe']=dict(name=a.probe,records=scores,sha=tr.digest(ROOT/'probe'/a.probe/'per_image.csv'))
    cfg=ROOT/'selection'/(a.name+'.json')
    with cfg.open('x',encoding='utf8') as f:json.dump(rec,f,ensure_ascii=False,indent=2)
    print(stamp(),key,'n',check(net),'loss',rec['mean_db'],'score',rec['score'],'SHA256',tr.digest(cfg))
    print(rec['speed'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('valid')
    p.add_argument('timing')
    p.add_argument('--probe')
    summary(p.parse_args())
