"""DIV2K validation diagnostics stratified by the original model's gain over bicubic."""
from pathlib import Path
import csv,math,json
import numpy as np
import sys
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]/'runs/x4/sub200'
def read(path):
    with open(path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def groups():
    ref=read(ROOT.parent/'compact/locked_valid/per_image.csv')
    base=read(ROOT.parent/'bicubic_valid.csv')
    assert len(ref)==len(base)==100 and all(a['id']==b['id'] for a,b in zip(ref,base))
    diff=np.array([float(a['psnr'])-float(b['psnr']) for a,b in zip(ref,base)])
    ix=(-diff).argsort()
    return [v['id'] for v in ref],ix

def compare(runs):
    ids,ix=groups()
    prior={'original':'original','seven':'sevenplus','six':'six','wide':'wide'}
    items=[]
    paths=[(key,ROOT.parent/'four/recovery_scores'/v/'per_image.csv') for key,v in prior.items()]
    for name in runs:
        directory=ROOT/name
        if (directory/'valid.json').is_file():
            for val in json.loads((directory/'valid.json').read_text(encoding='utf8')):
                paths.append((name+'/'+str(val['step']),directory/(val['tag']+'.csv')))
        elif (directory/'per_image.csv').is_file():paths.append((name,directory/'per_image.csv'))
    print('Run:  all, largest 10/25/50 baseline gains, other 50, 90th percentile loss, successes')
    for k,path in paths:
        rows=read(path)
        assert ids==[r['id'] for r in rows]
        losses=np.array([-float(r['delta']) for r in rows])[ix]
        data=dict(run=k,mean=losses.mean(),top10=losses[:10].mean(),top25=losses[:25].mean(),top50=losses[:50].mean(),
                  other50=losses[50:].mean(),p90=np.quantile(losses,.9),within=int((losses<.15).sum()))
        print(k,' '.join(f'{v:.5f}' for v in list(data.values())[1:-1]),data['within'])
        items.append(data)
    return items
if __name__=='__main__':compare(sys.argv[1:])
