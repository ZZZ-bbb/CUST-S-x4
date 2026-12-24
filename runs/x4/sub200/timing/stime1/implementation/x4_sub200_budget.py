"""Join an FPS screen with the corresponding development scores by checkpoint digest.

Use this solely to preselect architectures for training. A deployable result still
requires a new timing run on real frames, plus a frozen five-set assessment.
"""
import argparse,json,hashlib,csv,math
import numpy as np
from x4_sub200_quality import ROOT,read,groups

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def grid(name):
    assert name.isidentifier()
    obj=json.loads((ROOT/(name+'.json')).read_text(encoding='utf8'))
    labels={p.split('/')[0]+'_original':p for p in obj['sha']}
    assert len(labels)==len(obj['sha'])
    ref='parent' if obj['regular'] else 'parent_fast'
    rows={p:{} for p in labels.values()}
    for h in (720,1080):
        selected=[r for r in obj['results'] if r['output']==h]
        base=next(q for q in selected if q['tag']==ref)
        assert base['params']==296013 and abs(base['ms']*base['fps']-1000)<1e-6
        for r in selected:
            if r['tag']==ref:continue
            p=labels[r['tag']]
            assert digest(ROOT/p)==obj['sha'][p]
            assert 0<r['params']<200000 and r['params']==obj['params'][r['tag']]
            assert abs(r['ms']*r['fps']-1000)<1e-6 and abs(r['gain']-100*(r['fps']/base['fps']-1))<1e-6
            rows[p][h]=r
    assert all(set(v)=={720,1080} for v in rows.values())
    return rows,obj

def validation(name):
    assert name.isidentifier()
    folder=ROOT/'probe'/name
    meta=json.loads((folder/'selection.json').read_text(encoding='utf8'))
    ids,idx=groups()
    assert sorted(meta['order'])==ids and meta['top25']==[ids[i] for i in idx[:25]]
    scores=read(folder/'per_image.csv')
    summary=read(folder/'summary.csv')
    result={}
    for row in summary:
        p=row['model']
        assert digest(ROOT/p)==meta['hashes'][p]
        samples=[q for q in scores if q['model']==p]
        assert [s['id'] for s in samples]==meta['order'][:len(samples)]
        assert len(samples)==int(row['n'])==100 and p not in result
        byid={q['id']:-float(q['psnr']) for q in samples}
        loss={q['id']:float(q['loss']) for q in samples}
        base=read(ROOT.parent/'compact/locked_valid/per_image.csv')
        assert all(abs(float(q['psnr'])+byid[q['id']]-loss[q['id']])<1e-6 for q in base)
        d=np.array([loss[i] for i in ids])[idx]
        assert np.isfinite(d).all()
        expected=.65*d.mean()+.35*d[:25].mean()
        assert abs(expected-float(row['score']))<1.e-7
        result[p]=dict(mean=float(d.mean()),top25=float(d[:25].mean()),score=float(expected),
                       under=int((d<.15).sum()),p90=float(np.quantile(d,.9)))
    assert set(result)==set(meta['hashes']) and len(scores)==len(summary)*100
    return result,meta

def run(a):
    fast,config=grid(a.grid)
    assert not config['regular']
    dev,meta=validation(a.probe)
    assert meta['device']=='cuda' and meta['fast']
    if a.native:
        native,reg=grid(a.native)
        assert reg['regular'] and config['sha']==reg['sha'] and config['models']==reg['models']
    result=[]
    for key,row in dev.items():
        assert config['sha'][key]==meta['hashes'][key]
        table=fast[key]
        obs=dict(model=key,sha=meta['hashes'][key],n=table[720]['params'],**row,
             fps720=table[720]['fps'],fps1080=table[1080]['fps'],gain720=table[720]['gain'],gain1080=table[1080]['gain'])
        obs['min_gain']=min(obs['gain720'],obs['gain1080'])
        obs['meets_speed']=obs['min_gain']>=50
        if a.native:
            obs.update(native720=native[key][720]['gain'],native1080=native[key][1080]['gain'])
            obs['meets_both']=obs['meets_speed'] and min(obs['native720'],obs['native1080'])>=50
        result.append(obs)
    result.sort(key=lambda r:(r['score'],-r['min_gain'],r['n']))
    for r in result:
        r['pareto']=not any(s['score']<=r['score'] and s['min_gain']>=r['min_gain'] and
                  (s['score']<r['score'] or s['min_gain']>r['min_gain']) for s in result)
    folder=ROOT/'selection'
    files=[ROOT/(a.grid+'.json'),ROOT/'probe'/a.probe/'per_image.csv',ROOT/'probe'/a.probe/'selection.json']
    if a.native:files.append(ROOT/(a.native+'.json'))
    assert a.name.isidentifier() and not (folder/(a.name+'.json')).exists()
    with (folder/(a.name+'.csv')).open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    doc=dict(purpose='DIV2K and synthetic timing for candidate selection only',ranking=result,
        source={str(p.relative_to(ROOT).as_posix()):digest(p) for p in files})
    (folder/(a.name+'.json')).write_text(json.dumps(doc,indent=2),encoding='utf8')
    print('model | mean loss | top25 | score | matched speed gains % | native gains % | Pareto')
    for row in result:
        keys=['mean','top25','score','gain720','gain1080']+(['native720','native1080'] if a.native else [])
        print(row['model'],*[round(row[k],5 if k in keys[:3] else 2) for k in keys],row['pareto'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('grid')
    p.add_argument('probe')
    p.add_argument('--native')
    run(p.parse_args())
