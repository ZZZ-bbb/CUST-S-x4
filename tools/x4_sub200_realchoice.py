"""Select from the predeclared true-frame timing trials and DIV2K only."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from x4_sub200_budget import validation,digest
from x4_sub200 import ROOT,setup
from x4_sub200_speed import real_inputs,sources
from x4_four_eval import read,SHA,stamp,tr

def gains(a,b):
    x=np.asarray(a['observations'],dtype=float)
    y=np.asarray(b['observations'],dtype=float)
    assert x.shape==y.shape==(88,) and np.all(x>0) and np.all(y>0)
    ids=np.random.default_rng(5377).integers(0,88,size=(20000,88))
    assert abs(1000./np.median(y)-b['fps'])<1.e-7
    assert abs(1000./np.median(x)-a['fps'])<1.e-7
    point=100*(np.median(x)/np.median(y)-1)
    samples=100*(np.median(x[ids],axis=1)/np.median(y[ids],axis=1)-1)
    low,high=np.quantile(samples,[.025,.975])
    return float(point),float(low),float(high)

def run(a):
    setup()
    assert all(x.isidentifier() for x in [a.name,a.probe,*a.trials])
    scores,meta=validation(a.probe)
    assert meta['device']=='cuda' and meta['fast'] and meta['validation']==tr.digest(tr.MAN/'valid_x4.csv')
    actual=[r['id'] for r in real_inputs(88)]
    results=[]
    for name in a.trials:
        p=ROOT/'timing'/name
        t=read(p/'results.json')
        key=t['file']
        assert t['tag']==name and t['parent']==SHA
        assert t['model_code']==sources(ROOT/key)
        assert t['real_frames']==actual and len(set(actual))==t['rounds']==88
        assert t['sha']==meta['hashes'][key] and t['csv_sha']==digest(p/'fps.csv')
        assert t['batch']==1 and not t['tf32'] and t['dtype']=='fp32'
        assert t['params']['torch']==t['params']['fast']==meta['counts'][key]<200000
        assert t['params']['parent_fast']==t['params']['parent']==296013
        if not results:first=t
        for item in ('protocol','device','torch','script','same_kernels_ref','validation','model_code'):
            assert t[item]==first[item]
        row=dict(model=key,timing=name,sha=t['sha'],n=t['params']['fast'],**scores[key],
                 timing_sha=digest(p/'results.json'))
        for res in ('720p','1080p'):
            m=t['shapes'][res]
            for key1,old,new,field in [('matched','parent_fast','fast','matched_'),('native','parent','torch','')]:
                point,lo,hi=gains(m[old],m[new])
                for item,value in [('gain',point),('lo',lo),('hi',hi)]:
                    assert abs(m[new][field+item]-value)<1.e-7
                    row[key1+'_'+res+'_'+item]=value
                row[key1+'_'+res+'_fps']=m[new]['fps']
        modes=['matched','native'] if a.native else ['matched']
        row['eligible']=min(row[m+'_'+r+'_gain'] for m in modes for r in ('720p','1080p'))>=50.
        row['clear']=min(row[m+'_'+r+'_lo'] for m in modes for r in ('720p','1080p'))>=50.
        results.append(row)
    assert len({q['model'] for q in results})==len(results)
    results.sort(key=lambda q:(not q['clear'],not q['eligible'],q['score']))
    prefix=ROOT/'selection'/a.name
    with prefix.with_suffix('.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    info=dict(time=stamp(),probe=a.probe,screen_sha=digest(ROOT/'probe'/a.probe/'per_image.csv'),native=a.native,
          order='lower confidence limit passes, then point estimate passes, then lowest locked validation cost',
          trials=results,selected=results[0]['model'] if results[0]['eligible'] else None)
    with prefix.with_suffix('.json').open('x',encoding='utf8') as f:json.dump(info,f,indent=2)
    for q in results:
        print(q['timing'],q['model'],*[round(q[k],5) for k in ('mean','top25','score')],
              *[round(q[m+'_'+r+'_'+f],2) for m in modes for r in ('720p','1080p') for f in ('gain','lo','hi')])
    print('selected',info['selected'],results[0]['clear'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('probe')
    p.add_argument('trials',nargs='+')
    p.add_argument('--native',action='store_true')
    run(p.parse_args())
